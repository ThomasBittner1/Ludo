cmake_minimum_required(VERSION 3.8)
project(ludo_player)

find_package(ament_cmake REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_core REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BendRange.msg"
  "srv/AddPiece.srv"
  "srv/MovePiece.srv"
  "srv/RollDice.srv"
  "srv/GetPieces.srv"
  "srv/JogGrasp.srv"
  "srv/DefaultPose.srv"
  "srv/GetBendRanges.srv"
  DEPENDENCIES geometry_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

add_executable(ludo_player_node src/ludo_player_node.cpp src/scene.cpp src/piece_mover.cpp)
target_include_directories(ludo_player_node PRIVATE include)
target_compile_features(ludo_player_node PUBLIC cxx_std_17)
target_compile_options(ludo_player_node PRIVATE -Wall -Wextra -Wpedantic)
ament_target_dependencies(ludo_player_node moveit_ros_planning_interface moveit_core
  rclcpp rclcpp_action control_msgs visualization_msgs geometry_msgs)
target_link_libraries(ludo_player_node "${cpp_typesupport_target}")
install(TARGETS ludo_player_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
ament_export_dependencies(rosidl_default_runtime)
ament_package()
