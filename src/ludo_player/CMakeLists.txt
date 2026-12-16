cmake_minimum_required(VERSION 3.8)
project(ludo_player)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(angles REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Qhull REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_task_constructor_core REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Preserve the locations of MTC's indirect runtime dependencies even when the
# launch shell has only sourced the main ROS installation and this workspace.
set(runtime_dependency_prefixes "")
foreach(dependency_package moveit_task_constructor_core moveit_task_constructor_msgs rviz_marker_tools)
  get_filename_component(dependency_prefix "${${dependency_package}_DIR}/../../.." ABSOLUTE)
  list(APPEND runtime_dependency_prefixes "${dependency_prefix}")
endforeach()
list(REMOVE_DUPLICATES runtime_dependency_prefixes)
set(runtime_dependency_prefixes_yaml "prefixes:\n")
foreach(dependency_prefix IN LISTS runtime_dependency_prefixes)
  string(APPEND runtime_dependency_prefixes_yaml "  - \"${dependency_prefix}\"\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/runtime_dependency_prefixes.yaml"
  CONTENT "${runtime_dependency_prefixes_yaml}")

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TiltRange.msg"
  "msg/DetectedPiece.msg"
  "msg/PieceMove.msg"
  "msg/JointCalibrationSample.msg"
  "msg/JointCalibrationState.msg"
  "msg/JointCalibrationFeedback.msg"
  "srv/MovePiecePlan.srv"
  "srv/MovePieceExecute.srv"
  "srv/DiscardPlans.srv"
  "srv/RollDice.srv"
  "srv/RollDicePlan.srv"
  "srv/MoveArmSimple.srv"
  "srv/MoveArmHome.srv"
  "srv/GetTiltRangeTables.srv"
  "srv/MoveGripper.srv"
  DEPENDENCIES geometry_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

add_executable(ludo_player_node src/ludo_player_node.cpp src/scene.cpp src/bowl_collision.cpp
  src/transfer_floor.cpp src/joint_calibration.cpp src/calibrated_arm_execution.cpp src/robot_motion.cpp src/motion_safety.cpp src/arm_kinematics.cpp src/robot_services.cpp)
target_include_directories(ludo_player_node PRIVATE include)
target_compile_definitions(ludo_player_node PRIVATE
  LUDO_JOINT_CALIBRATION_YAML="${CMAKE_CURRENT_SOURCE_DIR}/config/joint_calibration.yaml"
  LUDO_BOWL_YAML="${CMAKE_CURRENT_SOURCE_DIR}/../../game/config/bowl.yaml")
target_compile_features(ludo_player_node PUBLIC cxx_std_17)
target_compile_options(ludo_player_node PRIVATE -Wall -Wextra -Wpedantic)
ament_target_dependencies(ludo_player_node moveit_ros_planning_interface moveit_core moveit_task_constructor_core
  rclcpp rclcpp_action control_msgs trajectory_msgs sensor_msgs std_msgs std_srvs visualization_msgs geometry_msgs ament_index_cpp angles)
target_link_libraries(ludo_player_node "${cpp_typesupport_target}" yaml-cpp::yaml-cpp Qhull::qhullcpp Qhull::qhull_r)
install(TARGETS ludo_player_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/runtime_dependency_prefixes.yaml"
  DESTINATION share/${PROJECT_NAME}/config)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../game/config/bowl.yaml"
  DESTINATION share/${PROJECT_NAME}/config)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
