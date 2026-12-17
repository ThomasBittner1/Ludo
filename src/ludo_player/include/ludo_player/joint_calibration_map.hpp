#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <rclcpp/rclcpp.hpp>

namespace ludo_player
{
struct CalibrationSample
{
    std::string sample_id;
    std::string calibration_group;
    int field_index = -1;
    std::array<double, 3> position_m{};
    std::array<double, 4> joint_offsets_radians{};
};

class JointCoordinateConverter;

class JointCalibrationMap
{
public:
    explicit JointCalibrationMap(const rclcpp::Node::SharedPtr& node);

    void reload_from_file();
    std::array<double, 4> interpolate(const std::array<double, 2>& position_xy_m) const;
    std::uint64_t revision() const;

private:
    friend class JointCoordinateConverter;

    std::array<double, 4> interpolate_unlocked(const std::array<double, 2>& position_xy_m) const;

    mutable std::shared_mutex mutex_;
    std::uint64_t revision_ = 0;
    std::filesystem::path configuration_path_;
    std::vector<CalibrationSample> samples_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
    std::vector<std::array<std::uint32_t, 2>> segments_;
    std::vector<Eigen::Matrix2d> inverse_triangles_;
    std::vector<std::array<std::uint32_t, 2>> boundary_edges_;
};
}  // namespace ludo_player
