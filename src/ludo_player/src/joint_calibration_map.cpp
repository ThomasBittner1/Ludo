#include <ludo_player/joint_calibration_map.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include <Eigen/Dense>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <angles/angles.h>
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

std::vector<CalibrationSample> read_samples(const YAML::Node& configuration)
{
    if (!configuration.IsMap() || !configuration["schema_version"] ||
        configuration["schema_version"].as<int>() != 2 || !configuration["samples"].IsSequence())
        throw std::invalid_argument("Joint calibration YAML needs schema_version: 2 and a samples list.");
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

template<std::size_t VertexCount>
std::vector<std::array<std::uint32_t, VertexCount>> read_topology(const YAML::Node& elements, const char* name)
{
    if (!elements.IsSequence())
        throw std::invalid_argument(std::string("Joint calibration needs a ") + name + " list.");
    std::vector<std::array<std::uint32_t, VertexCount>> topology;
    for (const auto& saved_element : elements)
        topology.push_back(saved_element.as<std::array<std::uint32_t, VertexCount>>());
    return topology;
}
}  // namespace

struct CalibrationSnapshot::Geometry
{
    std::vector<Eigen::Matrix2d> inverse_triangles;
    std::vector<std::array<std::uint32_t, 2>> boundary_edges;
};

CalibrationSnapshot::CalibrationSnapshot(std::uint64_t revision, std::vector<CalibrationSample> samples,
                                         std::vector<std::array<std::uint32_t, 3>> triangles,
                                         std::vector<std::array<std::uint32_t, 2>> segments)
    : revision(revision), samples(std::move(samples)), triangles(std::move(triangles)), segments(std::move(segments))
{
    std::set<std::string> sample_ids;
    const std::size_t sample_count = this->samples.size();
    for (std::size_t sample_index = 0; sample_index < sample_count; ++sample_index)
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
    const auto validate_elements = [sample_count](auto& elements)
    {
        for (auto& element : elements)
        {
            if (std::any_of(element.begin(), element.end(), [sample_count](auto index) { return index >= sample_count; }))
                throw std::invalid_argument("Calibration topology references an invalid sample index.");
            std::sort(element.begin(), element.end());
            if (std::adjacent_find(element.begin(), element.end()) != element.end())
                throw std::invalid_argument("Calibration topology vertices must be distinct.");
        }
        std::sort(elements.begin(), elements.end());
        if (std::adjacent_find(elements.begin(), elements.end()) != elements.end())
            throw std::invalid_argument("Calibration topology cannot contain duplicate elements.");
    };
    validate_elements(this->triangles);
    validate_elements(this->segments);
    if ((!this->triangles.empty() && !this->segments.empty()) ||
        (sample_count < 2 && (!this->triangles.empty() || !this->segments.empty())) ||
        (sample_count >= 2 && this->triangles.empty() && this->segments.empty()))
        throw std::invalid_argument("Calibration topology must be empty for zero/one samples, otherwise triangles or segments.");
    auto geometry = std::make_shared<Geometry>();
    geometry->boundary_edges = this->segments;
    std::map<std::array<std::uint32_t, 2>, std::size_t> edge_counts;
    for (const auto& triangle : this->triangles)
    {
        Eigen::Matrix2d triangle_axes_m;
        for (std::size_t axis_index = 0; axis_index < 2; ++axis_index)
        {
            triangle_axes_m(axis_index, 0) = this->samples[triangle[1]].position_m[axis_index] -
                                             this->samples[triangle[0]].position_m[axis_index];
            triangle_axes_m(axis_index, 1) = this->samples[triangle[2]].position_m[axis_index] -
                                             this->samples[triangle[0]].position_m[axis_index];
        }
        const double determinant_m2 = triangle_axes_m.determinant();
        if (!triangle_axes_m.allFinite() || !std::isfinite(determinant_m2) || determinant_m2 == 0.0)
            throw std::invalid_argument("Calibration topology contains a degenerate triangle.");
        const Eigen::Matrix2d inverse_triangle = triangle_axes_m.inverse();
        if (!inverse_triangle.allFinite())
            throw std::invalid_argument("Calibration triangle cannot be inverted.");
        geometry->inverse_triangles.push_back(inverse_triangle);
        for (std::size_t vertex_index = 0; vertex_index < triangle.size(); ++vertex_index)
        {
            std::array<std::uint32_t, 2> edge{triangle[vertex_index], triangle[(vertex_index + 1) % 3]};
            std::sort(edge.begin(), edge.end());
            ++edge_counts[edge];
        }
    }
    for (const auto& [edge, count] : edge_counts)
        if (count == 1)
            geometry->boundary_edges.push_back(edge);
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
            for (std::size_t triangle_index = 0; triangle_index < triangles.size() && !inside_triangle; ++triangle_index)
            {
                const auto& triangle = triangles[triangle_index];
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

JointCalibrationMap::JointCalibrationMap(const rclcpp::Node::SharedPtr& node)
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
    node->set_parameter(rclcpp::Parameter("joint_calibration_yaml", configuration_path_.string()));
    reload_from_file();
}

std::shared_ptr<const CalibrationSnapshot> JointCalibrationMap::snapshot() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return active_snapshot_;
}

void JointCalibrationMap::reload_from_file()
{
    std::lock_guard<std::mutex> lock(mutex_);
    try
    {
        const auto configuration = YAML::LoadFile(configuration_path_.string());
        const auto candidate_snapshot = std::make_shared<CalibrationSnapshot>(
            active_snapshot_ ? active_snapshot_->revision + 1 : 1, read_samples(configuration),
            read_topology<3>(configuration["triangles"], "triangles"),
            read_topology<2>(configuration["segments"], "segments"));
        const bool configuration_unchanged = active_snapshot_ &&
            active_snapshot_->triangles == candidate_snapshot->triangles &&
            active_snapshot_->segments == candidate_snapshot->segments &&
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
        if (!configuration_unchanged)
            active_snapshot_ = candidate_snapshot;
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error("Cannot reload joint calibration from " + configuration_path_.string() + ": " + error.what());
    }
}

}  // namespace ludo_player
