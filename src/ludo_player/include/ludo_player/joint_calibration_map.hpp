#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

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

struct CalibrationSnapshot
{
    explicit CalibrationSnapshot(std::uint64_t revision = 0, std::vector<CalibrationSample> samples = {},
                                 std::vector<std::array<std::uint32_t, 3>> triangles = {},
                                 std::vector<std::array<std::uint32_t, 2>> segments = {});

    std::uint64_t revision;
    std::vector<CalibrationSample> samples;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    std::vector<std::array<std::uint32_t, 2>> segments;

    std::array<double, 4> interpolate(const std::array<double, 2>& position_xy_m) const;

private:
    struct Geometry;
    std::shared_ptr<const Geometry> geometry_;
};

// Published snapshots remain valid when a requested reload changes the calibration.
class JointCalibrationMap
{
public:
    explicit JointCalibrationMap(const rclcpp::Node::SharedPtr& node);

    std::shared_ptr<const CalibrationSnapshot> snapshot() const;
    void reload_from_file();

private:
    mutable std::mutex mutex_;
    std::filesystem::path configuration_path_;
    std::shared_ptr<const CalibrationSnapshot> active_snapshot_;
};
}  // namespace ludo_player
