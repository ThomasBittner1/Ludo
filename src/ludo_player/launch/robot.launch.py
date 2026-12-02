"""Shared MoveIt and OpenMANIPULATOR-X launch for mock or real hardware."""

import math
import pathlib
import xml.etree.ElementTree

import ament_index_python.packages
import launch
import launch.actions
import launch.conditions
import launch.event_handlers
import launch.events
import launch.launch_description_sources
import launch.substitutions
import launch_ros.actions
import launch_ros.parameter_descriptions
import xacro
import yaml


def robot_descriptions(config, robot_config):
    """Prepare the URDF and SRDF descriptions for the Ludo robot."""
    robot = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(config / "ludo_robot.urdf.xacro")).toxml())
    for side in ("left", "right"):
        for mesh in robot.findall(f"link[@name='gripper_{side}_link']/*/geometry/mesh"):
            mesh.set("filename", f"package://ludo_player/config/meshes/gripper_{side}_palm_no_pads.stl")

    semantic = xml.etree.ElementTree.parse(robot_config / "open_manipulator_x.srdf").getroot()
    for end_effector in semantic.findall("end_effector"):
        semantic.remove(end_effector)
    for posture in semantic.findall("group_state[@group='gripper']"):
        semantic.remove(posture)
    gripper_semantic = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(config / "gripper.srdf.xacro")).toxml())
    for element in gripper_semantic:
        for existing in semantic.findall(element.tag):
            if element.get("name") is not None and existing.get("name") == element.get("name"):
                semantic.remove(existing)
        semantic.append(element)
    return {
        "robot_description": xml.etree.ElementTree.tostring(robot, encoding="unicode"),
        "robot_description_semantic": xml.etree.ElementTree.tostring(semantic, encoding="unicode"),
    }


def launch_robot(context):
    config = pathlib.Path(ament_index_python.packages.get_package_share_directory("ludo_player")) / "config"
    moveit_config = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_moveit_config")) / "config"
    robot_config = moveit_config / "open_manipulator_x"
    bringup_config = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_bringup")
    ) / "config" / "open_manipulator_x"
    use_mock_hardware = launch.substitutions.LaunchConfiguration(
        "use_mock_hardware", default="true").perform(context)

    descriptions = {
        **robot_descriptions(config, robot_config),
        "robot_description_kinematics": yaml.safe_load((robot_config / "kinematics.yaml").read_text()),
    }
    configuration = {
        **descriptions,
        "robot_description_planning": yaml.safe_load((robot_config / "joint_limits.yaml").read_text()),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": yaml.safe_load((moveit_config / "ompl_planning.yaml").read_text()),
        **yaml.safe_load((robot_config / "moveit_controllers.yaml").read_text()),
        # Shared by MoveIt execution and the prepared-task starting-state check.
        "trajectory_execution.allowed_start_tolerance": math.radians(2.0),
    }
    # without the following line, checks sometimes where too wide so that collision checking went unstable
    configuration["ompl"].setdefault("arm", {})["longest_valid_segment_fraction"] = 0.0001
    state_publisher = launch_ros.actions.Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="screen",
        name="ludo_robot_state_publisher",
        parameters=[{"robot_description": descriptions["robot_description"]}],
    )
    control = launch_ros.actions.Node(
        package="controller_manager", executable="ros2_control_node", output="screen",
        parameters=[str(bringup_config / "hardware_controller_manager.yaml")],
        remappings=[("~/robot_description", "/robot_description")],
    )
    spawner = launch_ros.actions.Node(
        package="controller_manager", executable="spawner", output="screen",
        arguments=["joint_state_broadcaster", "arm_controller", "gripper_controller",
                   "--controller-manager-timeout", "30"],
    )
    move_group = launch_ros.actions.Node(
        package="moveit_ros_move_group", executable="move_group", output="screen",
        parameters=[configuration, {
            "allow_trajectory_execution": True,
            "publish_robot_description": True,
            "publish_robot_description_semantic": True,
            "publish_planning_scene": True,
            "publish_geometry_updates": True,
            "publish_state_updates": True,
            "publish_transforms_updates": True,
        }],
    )
    initial_positions = yaml.safe_load((config / "initial_positions.yaml").read_text())
    default_positions = initial_positions["joint_trajectory_executor"]["ros__parameters"]["home"]
    player = launch_ros.actions.Node(
        package="ludo_player", executable="ludo_player_node", output="screen",
        parameters=[configuration, {"default_joint_positions": default_positions,
                                    "joint_state_wait_timeout": launch_ros.parameter_descriptions.ParameterValue(
                                        launch.substitutions.LaunchConfiguration("joint_state_wait_timeout"), value_type=float),
                                    "bowl_yaml": launch_ros.parameter_descriptions.ParameterValue(
                                        launch.substitutions.LaunchConfiguration("bowl_yaml"), value_type=str)}],
    )
    rviz = launch_ros.actions.Node(
        package="rviz2", executable="rviz2", output="screen",
        arguments=["-d", str(config / "ludo_player.rviz")], parameters=[descriptions],
        condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration("rviz")),
    )

    if use_mock_hardware == "false":
        # The vendor launch owns hardware, controllers and the startup pose.
        # Keep its stock model/TF separate from our padded gripper model.
        bringup = launch.actions.GroupAction([
            launch_ros.actions.SetRemap(src="robot_state_publisher:/robot_description", dst="/bringup/robot_description"),
            launch_ros.actions.SetRemap(src="controller_manager:/robot_description", dst="/bringup/robot_description"),
            launch_ros.actions.SetRemap(src="robot_state_publisher:/tf", dst="/bringup/tf"),
            launch_ros.actions.SetRemap(src="robot_state_publisher:/tf_static", dst="/bringup/tf_static"),
            launch.actions.IncludeLaunchDescription(
                launch.launch_description_sources.PythonLaunchDescriptionSource(
                    str(bringup_config.parents[1] / "launch" / "open_manipulator_x.launch.py")),
                launch_arguments={
                    "port_name": launch.substitutions.LaunchConfiguration("port_name"),
                    "init_position": launch.substitutions.LaunchConfiguration("init_position"),
                    "init_position_file": str(config / "initial_positions.yaml"),
                    "start_rviz": "false",
                }.items(),
            ),
        ], scoped=False)
        return [bringup, state_publisher, move_group, player, rviz]

    def controllers_ready(event, context):
        if event.returncode != 0:
            return [launch.actions.EmitEvent(event=launch.events.Shutdown(reason="Robot controllers failed"))]
        return [move_group, player, rviz]

    return [
        state_publisher,
        control,
        launch.actions.RegisterEventHandler(launch.event_handlers.OnProcessExit(
            target_action=spawner, on_exit=controllers_ready)),
        spawner,
    ]


def generate_launch_description():
    return launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument("joint_state_wait_timeout", default_value="10.0",
                                            description="Maximum seconds for a wait stage to reach its planned joint state."),
        launch.actions.DeclareLaunchArgument("bowl_yaml", default_value="",
                                            description="Bowl YAML path; empty uses the workspace setup file."),
        launch.actions.DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        launch.actions.DeclareLaunchArgument("port_name", default_value="/dev/ttyUSB0",
                                            description="Serial port for the real robot."),
        launch.actions.DeclareLaunchArgument("init_position", default_value="true", choices=["true", "false"],
                                            description="Run the configured startup pose for the real arm."),
        launch.actions.OpaqueFunction(function=launch_robot),
    ])
