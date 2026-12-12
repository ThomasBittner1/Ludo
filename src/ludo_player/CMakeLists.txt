cmake_minimum_required(VERSION 3.8)
project(ludo_player)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(angles REQUIRED)
find_package(yaml-cpp REQUIRED)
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

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TiltRange.msg"
  "msg/DetectedPiece.msg"
  "msg/PieceMove.msg"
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
  src/transfer_floor.cpp src/robot_motion.cpp src/motion_safety.cpp src/arm_kinematics.cpp src/robot_services.cpp)
target_include_directories(ludo_player_node PRIVATE include)
target_compile_definitions(ludo_player_node PRIVATE
  LUDO_BOWL_YAML="${CMAKE_CURRENT_SOURCE_DIR}/../../game/setup/bowl.yaml")
target_compile_features(ludo_player_node PUBLIC cxx_std_17)
target_compile_options(ludo_player_node PRIVATE -Wall -Wextra -Wpedantic)
ament_target_dependencies(ludo_player_node moveit_ros_planning_interface moveit_core moveit_task_constructor_core
  rclcpp rclcpp_action control_msgs trajectory_msgs sensor_msgs std_msgs std_srvs visualization_msgs geometry_msgs ament_index_cpp angles)
target_link_libraries(ludo_player_node "${cpp_typesupport_target}" yaml-cpp::yaml-cpp)
install(TARGETS ludo_player_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../game/setup/bowl.yaml"
  DESTINATION share/${PROJECT_NAME}/config)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
