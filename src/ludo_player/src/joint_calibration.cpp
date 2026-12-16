#include <ludo_player/joint_calibration.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <angles/angles.h>
#include <libqhullcpp/Qhull.h>
#include <libqhullcpp/QhullError.h>
#include <libqhullcpp/QhullFacetList.h>
#include <libqhullcpp/QhullVertexSet.h>
#include <yaml-cpp/yaml.h>

namespace ludo_player
{
namespace
{
constexpr double DUPLICATE_POSITION_DISTANCE_M = 1e-12;

double squared_xy_distance(const std::array<double, 3>& first_position_m,
                           const std::array<double, 3>& second_position_m)
{
    const double distance_x_m = first_position_m[0] - second_position_m[0];
    const double distance_y_m = first_position_m[1] - second_position_m[1];
    return distance_x_m * distance_x_m + distance_y_m * distance_y_m;
}

void validate_sample(const CalibrationSample& sample)
{
    if (sample.sample_id.empty() || sample.sample_id.size() > 128 ||
        sample.sample_id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:") !=
            std::string::npos)
        throw std::invalid_argument("Calibration sample ID must contain letters, numbers, '-', '_', '.', or ':'.");
    if (sample.calibration_group != "board" && sample.calibration_group != "bowl")
        throw std::invalid_argument("Calibration group must be 'board' or 'bowl'.");
    if (sample.field_index < -1 || (sample.calibration_group == "bowl" && sample.field_index != -1))
        throw std::invalid_argument("Calibration field index must be -1 or a board field index.");
    if (!std::all_of(sample.position_m.begin(), sample.position_m.end(),
                     [](double coordinate_m) { return std::isfinite(coordinate_m); }))
        throw std::invalid_argument("Calibration position must contain three finite world coordinates in metres.");
    if (!std::all_of(sample.joint_offsets_radians.begin(), sample.joint_offsets_radians.end(),
                     [](double joint_offset_radians)
                     {
                         return std::isfinite(joint_offset_radians) &&
                                std::abs(joint_offset_radians) <= angles::from_degrees(5.0) + 1e-12;
                     }))
        throw std::invalid_argument("Calibration offsets must contain four finite angles within +/-5 degrees.");
}

std::vector<CalibrationSample> read_samples(const std::filesystem::path& configuration_path)
{
    const auto configuration = YAML::LoadFile(configuration_path.string());
    if (!configuration.IsMap() || !configuration["schema_version"] ||
        configuration["schema_version"].as<int>() != 1 || !configuration["samples"].IsSequence())
        throw std::invalid_argument("Joint calibration YAML needs schema_version: 1 and a samples list.");
    std::vector<CalibrationSample> samples;
    for (const auto& saved_sample : configuration["samples"])
    {
        CalibrationSample sample;
        sample.sample_id = saved_sample["sample_id"].as<std::string>();
        sample.calibration_group = saved_sample["calibration_group"].as<std::string>();
        sample.field_index = saved_sample["field_index"].as<int>(-1);
        const auto position_m = saved_sample["position_m"];
        const auto offsets_degrees = saved_sample["joint_offsets_degrees"];
        if (!position_m.IsSequence() || position_m.size() != 3 || !offsets_degrees.IsSequence() ||
            offsets_degrees.size() != 4)
            throw std::invalid_argument("Calibration samples need position_m[3] and joint_offsets_degrees[4].");
        for (std::size_t axis_index = 0; axis_index < sample.position_m.size(); ++axis_index)
            sample.position_m[axis_index] = position_m[axis_index].as<double>();
        for (std::size_t joint_index = 0; joint_index < sample.joint_offsets_radians.size(); ++joint_index)
            sample.joint_offsets_radians[joint_index] = angles::from_degrees(offsets_degrees[joint_index].as<double>());
        samples.push_back(std::move(sample));
    }
    return samples;
}
}  // namespace

struct CalibrationSnapshot::Geometry
{
    std::vector<std::array<std::uint32_t, 3>> triangles;
    std::vector<Eigen::Matrix2d> inverse_triangles;
    std::vector<std::array<std::uint32_t, 2>> boundary_edges;
};

CalibrationSnapshot::CalibrationSnapshot(std::uint64_t revision, std::vector<CalibrationSample> samples)
    : revision(revision), samples(std::move(samples))
{
    std::set<std::string> sample_ids;
    for (std::size_t sample_index = 0; sample_index < this->samples.size(); ++sample_index)
    {
        const auto& sample = this->samples[sample_index];
        validate_sample(sample);
        if (!sample_ids.insert(sample.sample_id).second)
            throw std::invalid_argument("Duplicate calibration sample ID: " + sample.sample_id);
        for (std::size_t earlier_index = 0; earlier_index < sample_index; ++earlier_index)
            if (squared_xy_distance(sample.position_m, this->samples[earlier_index].position_m) <=
                DUPLICATE_POSITION_DISTANCE_M * DUPLICATE_POSITION_DISTANCE_M)
                throw std::invalid_argument("Calibration samples cannot share the same world XY position; update the existing sample.");
    }
    auto geometry = std::make_shared<Geometry>();
    const std::size_t sample_count = this->samples.size();
    if (sample_count >= 2)
    {
        Eigen::Matrix<double, Eigen::Dynamic, 2> marker_positions_xy_m(sample_count, 2);
        for (std::size_t sample_index = 0; sample_index < sample_count; ++sample_index)
            marker_positions_xy_m.row(sample_index) << this->samples[sample_index].position_m[0],
                this->samples[sample_index].position_m[1];
        const Eigen::Matrix<double, Eigen::Dynamic, 2> centered_marker_positions_xy_m =
            marker_positions_xy_m.rowwise() - marker_positions_xy_m.colwise().mean();
        const Eigen::JacobiSVD<Eigen::Matrix<double, Eigen::Dynamic, 2>> decomposition(
            centered_marker_positions_xy_m, Eigen::ComputeFullV);
        const auto& singular_values = decomposition.singularValues();
        if (sample_count > 2 && singular_values[1] > singular_values[0] * 1e-10)
        {
            if (sample_count == 3)
                geometry->triangles.push_back({0, 1, 2});
            else // Match SciPy's two-dimensional Delaunay options for larger maps.
            {
                if (sample_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("Too many calibration samples.");
                std::vector<double> coordinates_xy_m;
                coordinates_xy_m.reserve(2 * sample_count);
                for (const auto& sample : this->samples)
                {
                    coordinates_xy_m.push_back(sample.position_m[0]);
                    coordinates_xy_m.push_back(sample.position_m[1]);
                }
                try
                {
                    std::ostringstream triangulation_errors;
                    orgQhull::Qhull triangulation;
                    triangulation.setErrorStream(&triangulation_errors);
                    triangulation.runQhull("joint calibration", 2, static_cast<int>(sample_count),
                                            coordinates_xy_m.data(), "d Qbb Qc Qz Q12 Qt");
                    for (const auto& facet : triangulation.facetList())
                        if (!facet.isUpperDelaunay())
                        {
                            std::array<std::uint32_t, 3> triangle{};
                            std::size_t vertex_count = 0;
                            for (const auto& vertex : facet.vertices())
                            {
                                const int sample_index = vertex.point().id();
                                if (sample_index < 0 || static_cast<std::size_t>(sample_index) >= sample_count ||
                                    vertex_count == triangle.size())
                                    throw std::invalid_argument("Calibration triangulation contains an invalid vertex.");
                                triangle[vertex_count++] = static_cast<std::uint32_t>(sample_index);
                            }
                            if (vertex_count != triangle.size())
                                throw std::invalid_argument("Calibration triangulation contains a non-triangle facet.");
                            std::sort(triangle.begin(), triangle.end());
                            geometry->triangles.push_back(triangle);
                        }
                }
                catch (const orgQhull::QhullError& error)
                {
                    throw std::invalid_argument(std::string("Could not triangulate the calibration samples: ") + error.what());
                }
                std::sort(geometry->triangles.begin(), geometry->triangles.end());
                if (geometry->triangles.empty())
                    throw std::invalid_argument("Calibration triangulation produced no triangles.");
            }
            std::map<std::array<std::uint32_t, 2>, std::size_t> edge_counts;
            for (const auto& triangle : geometry->triangles)
            {
                Eigen::Matrix2d triangle_axes_m;
                for (std::size_t axis_index = 0; axis_index < 2; ++axis_index)
                {
                    triangle_axes_m(axis_index, 0) = this->samples[triangle[1]].position_m[axis_index] -
                                                     this->samples[triangle[0]].position_m[axis_index];
                    triangle_axes_m(axis_index, 1) = this->samples[triangle[2]].position_m[axis_index] -
                                                     this->samples[triangle[0]].position_m[axis_index];
                }
                if (triangle_axes_m.determinant() == 0.0)
                    throw std::invalid_argument("Calibration triangulation contains a degenerate triangle.");
                geometry->inverse_triangles.push_back(triangle_axes_m.inverse());
                for (std::size_t vertex_index = 0; vertex_index < triangle.size(); ++vertex_index)
                {
                    std::array<std::uint32_t, 2> edge{triangle[vertex_index], triangle[(vertex_index + 1) % 3]};
                    std::sort(edge.begin(), edge.end());
                    ++edge_counts[edge];
                }
            }
            for (const auto& [edge, edge_count] : edge_counts)
            {
                edges.push_back(edge);
                if (edge_count == 1)
                    geometry->boundary_edges.push_back(edge);
            }
        }
        else // Two or collinear anchors interpolate along their ordered edge chain.
        {
            const Eigen::VectorXd marker_projections = centered_marker_positions_xy_m * decomposition.matrixV().col(0);
            std::vector<std::uint32_t> sample_indices(sample_count);
            for (std::size_t sample_index = 0; sample_index < sample_count; ++sample_index)
                sample_indices[sample_index] = static_cast<std::uint32_t>(sample_index);
            std::sort(sample_indices.begin(), sample_indices.end(), [&](std::uint32_t first_index, std::uint32_t second_index)
                        { return marker_projections[first_index] < marker_projections[second_index]; });
            for (std::size_t sample_index = 1; sample_index < sample_count; ++sample_index)
                edges.push_back({sample_indices[sample_index - 1], sample_indices[sample_index]});
            geometry->boundary_edges = edges;
        }
    }
    geometry_ = std::move(geometry);
}

std::array<double, 4> CalibrationSnapshot::interpolate(const std::array<double, 2>& position_xy_m) const
{
    if (!std::isfinite(position_xy_m[0]) || !std::isfinite(position_xy_m[1]))
        throw std::invalid_argument("Calibration interpolation requires finite world XY coordinates.");
    std::array<double, 4> offsets_radians{};
    if (samples.size() == 1)
        offsets_radians = samples.front().joint_offsets_radians;
    else if (samples.size() >= 2)
    {
        std::optional<std::size_t> exact_sample_index;
        for (std::size_t sample_index = 0; sample_index < samples.size(); ++sample_index)
        {
            const double distance_x_m = position_xy_m[0] - samples[sample_index].position_m[0];
            const double distance_y_m = position_xy_m[1] - samples[sample_index].position_m[1];
            if (distance_x_m * distance_x_m + distance_y_m * distance_y_m <= 1e-24)
                exact_sample_index = sample_index;
        }
        if (exact_sample_index)
            offsets_radians = samples[*exact_sample_index].joint_offsets_radians;
        else // Use barycentric weights inside the mesh, or its nearest boundary outside it.
        {
            bool inside_triangle = false;
            for (std::size_t triangle_index = 0; triangle_index < geometry_->triangles.size() && !inside_triangle; ++triangle_index)
            {
                const auto& triangle = geometry_->triangles[triangle_index];
                const Eigen::Vector2d displacement_m(position_xy_m[0] - samples[triangle[0]].position_m[0],
                                                       position_xy_m[1] - samples[triangle[0]].position_m[1]);
                const Eigen::Vector2d barycentric_tail = geometry_->inverse_triangles[triangle_index] * displacement_m;
                std::array<double, 3> weights{1.0 - barycentric_tail.sum(), barycentric_tail[0], barycentric_tail[1]};
                if (std::all_of(weights.begin(), weights.end(), [](double weight) { return weight >= -1e-10; }))
                {
                    double weight_sum = 0.0;
                    for (auto& weight : weights)
                    {
                        weight = std::clamp(weight, 0.0, 1.0);
                        weight_sum += weight;
                    }
                    for (std::size_t joint_index = 0; joint_index < offsets_radians.size(); ++joint_index)
                        for (std::size_t vertex_index = 0; vertex_index < triangle.size(); ++vertex_index)
                            offsets_radians[joint_index] += weights[vertex_index] / weight_sum *
                                                           samples[triangle[vertex_index]].joint_offsets_radians[joint_index];
                    inside_triangle = true;
                }
            }
            if (!inside_triangle)
            {
                double nearest_squared_distance_m = std::numeric_limits<double>::infinity();
                for (const auto& edge : geometry_->boundary_edges)
                {
                    const auto& first_position_m = samples[edge[0]].position_m;
                    const auto& second_position_m = samples[edge[1]].position_m;
                    const double edge_x_m = second_position_m[0] - first_position_m[0];
                    const double edge_y_m = second_position_m[1] - first_position_m[1];
                    const double edge_fraction = std::clamp(((position_xy_m[0] - first_position_m[0]) * edge_x_m +
                                                              (position_xy_m[1] - first_position_m[1]) * edge_y_m) /
                                                                 (edge_x_m * edge_x_m + edge_y_m * edge_y_m), 0.0, 1.0);
                    const double distance_x_m = position_xy_m[0] - first_position_m[0] - edge_fraction * edge_x_m;
                    const double distance_y_m = position_xy_m[1] - first_position_m[1] - edge_fraction * edge_y_m;
                    const double squared_distance_m = distance_x_m * distance_x_m + distance_y_m * distance_y_m;
                    if (squared_distance_m < nearest_squared_distance_m)
                    {
                        nearest_squared_distance_m = squared_distance_m;
                        for (std::size_t joint_index = 0; joint_index < offsets_radians.size(); ++joint_index)
                            offsets_radians[joint_index] =
                                (1.0 - edge_fraction) * samples[edge[0]].joint_offsets_radians[joint_index] +
                                edge_fraction * samples[edge[1]].joint_offsets_radians[joint_index];
                    }
                }
            }
        }
    }
    return offsets_radians;
}

JointCalibration::JointCalibration(const rclcpp::Node::SharedPtr& node)
{
    if (!node->has_parameter("joint_calibration_yaml"))
        node->declare_parameter("joint_calibration_yaml", std::string(LUDO_JOINT_CALIBRATION_YAML));
    const auto requested_path = node->get_parameter("joint_calibration_yaml").as_string();
    configuration_path_ = requested_path.empty() ? LUDO_JOINT_CALIBRATION_YAML : requested_path;
    if (!std::filesystem::exists(configuration_path_) &&
        (requested_path.empty() || requested_path == LUDO_JOINT_CALIBRATION_YAML))
        configuration_path_ = std::filesystem::path(ament_index_cpp::get_package_share_directory("ludo_player")) /
                              "config" / "joint_calibration.yaml";
    configuration_path_ = std::filesystem::canonical(configuration_path_);
    reload();
}

std::shared_ptr<const CalibrationSnapshot> JointCalibration::snapshot() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return active_snapshot_;
}

void JointCalibration::reload()
{
    std::lock_guard<std::mutex> lock(mutex_);
    try
    {
        const auto candidate_snapshot = std::make_shared<CalibrationSnapshot>(
            active_snapshot_ ? active_snapshot_->revision + 1 : 1, read_samples(configuration_path_));
        const bool samples_unchanged = active_snapshot_ &&
            active_snapshot_->samples.size() == candidate_snapshot->samples.size() &&
            std::equal(active_snapshot_->samples.begin(), active_snapshot_->samples.end(),
                       candidate_snapshot->samples.begin(), [](const CalibrationSample& first_sample,
                                                                const CalibrationSample& second_sample)
                       {
                           return first_sample.sample_id == second_sample.sample_id &&
                                  first_sample.calibration_group == second_sample.calibration_group &&
                                  first_sample.field_index == second_sample.field_index &&
                                  first_sample.position_m == second_sample.position_m &&
                                  first_sample.joint_offsets_radians == second_sample.joint_offsets_radians;
                       });
        if (!samples_unchanged)
            active_snapshot_ = candidate_snapshot;
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error("Cannot reload joint calibration from " + configuration_path_.string() + ": " + error.what());
    }
}

std::string JointCalibration::configuration_path() const
{
    return configuration_path_.string();
}
}  // namespace ludo_player
