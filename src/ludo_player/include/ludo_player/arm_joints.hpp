#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <string>

namespace ludo_player
{
inline constexpr std::size_t ARM_JOINT_COUNT = 4;
inline constexpr std::array<const char*, ARM_JOINT_COUNT> ARM_JOINT_NAMES{{"joint1", "joint2", "joint3", "joint4"}};

// Every arm-angle array follows ARM_JOINT_NAMES order: joint1 through joint4, in radians.
using ArmJointRadians = std::array<double, ARM_JOINT_COUNT>;

inline std::map<std::string, double> to_named_arm_joint_radians(const ArmJointRadians& arm_joint_radians)
{
    std::map<std::string, double> joint_radians_by_name;
    for (std::size_t joint_index = 0; joint_index < ARM_JOINT_COUNT; ++joint_index)
        joint_radians_by_name.emplace(ARM_JOINT_NAMES[joint_index], arm_joint_radians[joint_index]);
    return joint_radians_by_name;
}
}  // namespace ludo_player
