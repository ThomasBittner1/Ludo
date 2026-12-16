"""Shared MoveIt and OpenMANIPULATOR-X launch for mock or real hardware."""

import math
import os
import pathlib
import xml.etree.ElementTree

import ament_index_python.packages
import launch
import launch.actions
import launch.conditions
import launch.event_handlers
import launch.events
import launch.substitutions
import launch_ros.actions
import launch_ros.parameter_descriptions
import xacro
import yaml


def game_player_environment(context, ludo_config_directory):
    """Make MTC and its indirect libraries available in a partially sourced shell."""
    dependency_prefixes = yaml.safe_load(
        (ludo_config_directory / "runtime_dependency_prefixes.yaml").read_text())["prefixes"]
    environment = {}
    for variable_name, directory_suffix in (("AMENT_PREFIX_PATH", ""), ("LD_LIBRARY_PATH", "lib")):
        dependency_paths = [str(pathlib.Path(prefix) / directory_suffix) for prefix in dependency_prefixes]
        inherited_paths = [directory for directory in context.environment.get(variable_name, "").split(os.pathsep)
                           if directory]
        environment[variable_name] = os.pathsep.join(dict.fromkeys(dependency_paths + inherited_paths))
    return environment


def robot_descriptions(ludo_config_directory, robot_config_directory):
    """Prepare the URDF and SRDF descriptions for the Ludo robot."""
    robot_xml = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(ludo_config_directory / "ludo_robot.urdf.xacro")).toxml())
    for side in ("left", "right"):
        for mesh in robot_xml.findall(f"link[@name='gripper_{side}_link']/*/geometry/mesh"):
            mesh.set("filename", f"package://ludo_player/config/meshes/gripper_{side}_palm_no_pads.stl")

    semantic_xml = xml.etree.ElementTree.parse(robot_config_directory / "open_manipulator_x.srdf").getroot()
    for end_effector in semantic_xml.findall("end_effector"):
        semantic_xml.remove(end_effector)
    for posture in semantic_xml.findall("group_state[@group='gripper']"):
        semantic_xml.remove(posture)
    gripper_semantic_xml = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(ludo_config_directory / "gripper.srdf.xacro")).toxml())
    for element in gripper_semantic_xml:
        for existing in semantic_xml.findall(element.tag):
            if element.get("name") is not None and existing.get("name") == element.get("name"):
                semantic_xml.remove(existing)
        semantic_xml.append(element)
    return {
        "robot_description": xml.etree.ElementTree.tostring(robot_xml, encoding="unicode"),
        "robot_description_semantic": xml.etree.ElementTree.tostring(semantic_xml, encoding="unicode"),
    }


def real_robot_hardware_description(port_name):
    description_directory = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_description"))
    hardware_xml = xml.etree.ElementTree.fromstring(xacro.process_file(
        str(description_directory / "urdf" / "open_manipulator_x" / "open_manipulator_x.urdf.xacro"),
        mappings={"prefix": "", "use_sim": "false", "use_mock_hardware": "false",
                  "mock_sensor_commands": "false", "port_name": port_name,
                  "ros2_control_type": "open_manipulator_x_position"}).toxml())
    for motor_gpio in hardware_xml.findall("ros2_control/gpio"):
        if motor_gpio.findtext("param[@name='type']") == "dxl":
            if motor_gpio.find("state_interface[@name='Present Temperature']") is None:
                # Read temperature in the normal grouped sensor read, without a blocking service callback.
                xml.etree.ElementTree.SubElement(motor_gpio, "state_interface", {"name": "Present Temperature"})
    return xml.etree.ElementTree.tostring(hardware_xml, encoding="unicode")


def real_hardware_actions(context, ludo_config_directory, bringup_config_directory):
    hardware_description = real_robot_hardware_description(
        launch.substitutions.LaunchConfiguration("port_name").perform(context))
    hardware_parameters = {"robot_description": hardware_description}
    controller_manager_node = launch_ros.actions.Node(
        package="controller_manager", executable="ros2_control_node", output="both",
        parameters=[hardware_parameters, str(bringup_config_directory / "hardware_controller_manager.yaml")])
    hardware_state_publisher_node = launch_ros.actions.Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="both",
        parameters=[{**hardware_parameters, "use_sim_time": False}],
        remappings=[("joint_states", "/hardware/joint_states")])
    controller_spawner_node = launch_ros.actions.Node(
        package="controller_manager", executable="spawner", output="both",
        arguments=["arm_controller", "gripper_controller", "joint_state_broadcaster",
                   "--controller-ros-args=--remap /joint_states:=/hardware/joint_states"],
        parameters=[hardware_parameters])
    initial_pose_node = launch_ros.actions.Node(
        package="open_manipulator_bringup", executable="joint_trajectory_executor", output="both",
        parameters=[str(ludo_config_directory / "initial_positions.yaml"),
                    {"joint_states_topic": "/hardware/joint_states"}],
        condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration("init_position")))

    def controllers_ready(controller_exit_event, context):
        if controller_exit_event.returncode == 0:
            return [initial_pose_node]
        else:  # Never request startup movement after a controller failed to start.
            return [launch.actions.EmitEvent(event=launch.events.Shutdown(reason="Robot controllers failed"))]

    return [controller_manager_node, hardware_state_publisher_node,
            launch.actions.RegisterEventHandler(launch.event_handlers.OnProcessExit(
                target_action=controller_spawner_node, on_exit=controllers_ready)), controller_spawner_node]


def launch_robot(context):
    ludo_config_directory = pathlib.Path(ament_index_python.packages.get_package_share_directory("ludo_player")) / "config"
    moveit_config_directory = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_moveit_config")) / "config"
    robot_config_directory = moveit_config_directory / "open_manipulator_x"
    bringup_config_directory = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_bringup")
    ) / "config" / "open_manipulator_x"
    mock_hardware_setting = launch.substitutions.LaunchConfiguration(
        "use_mock_hardware", default="true").perform(context)

    robot_description_parameters = {
        **robot_descriptions(ludo_config_directory, robot_config_directory),
        "robot_description_kinematics": yaml.safe_load((robot_config_directory / "kinematics.yaml").read_text()),
    }
    moveit_parameters = {
        **robot_description_parameters,
        "robot_description_planning": yaml.safe_load((robot_config_directory / "joint_limits.yaml").read_text()),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": yaml.safe_load((moveit_config_directory / "ompl_planning.yaml").read_text()),
        **yaml.safe_load((robot_config_directory / "moveit_controllers.yaml").read_text()),
        # Shared by MoveIt execution and the prepared-task starting-state check.
        "trajectory_execution.allowed_start_tolerance": math.radians(5.0),
        # Allow the controller's 10-second goal grace period plus a reporting margin.
        "trajectory_execution.allowed_goal_duration_margin": 10.5,
    }
    # Keep collision checks finer than the OMPL default of 0.01.
    moveit_parameters["ompl"].setdefault("arm", {})["longest_valid_segment_fraction"] = 0.001
    # Keep grasp-frame path constraints in joint space, including fixed links outside the arm group.
    moveit_parameters["ompl"]["arm"]["enforce_joint_model_state_space"] = True
    state_publisher_node = launch_ros.actions.Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="screen",
        name="ludo_robot_state_publisher",
        parameters=[{"robot_description": robot_description_parameters["robot_description"]}],
    )
    controller_manager_node = launch_ros.actions.Node(
        package="controller_manager", executable="ros2_control_node", output="screen",
        parameters=[str(bringup_config_directory / "hardware_controller_manager.yaml")],
        remappings=[("~/robot_description", "/robot_description")],
    )
    controller_spawner_node = launch_ros.actions.Node(
        package="controller_manager", executable="spawner", output="screen",
        arguments=["joint_state_broadcaster", "arm_controller", "gripper_controller",
                   "--param-file", str(ludo_config_directory / "arm_controller.yaml"),
                   "--controller-manager-timeout", "30",
                   "--controller-ros-args=--remap /joint_states:=/hardware/joint_states"],
    )
    move_group_node = launch_ros.actions.Node(
        package="moveit_ros_move_group", executable="move_group", output="screen",
        parameters=[moveit_parameters, {
            # Game/calibration execution uses the calibrated C++ path.
            "allow_trajectory_execution": False,
            "publish_robot_description": True,
            "publish_robot_description_semantic": True,
            "publish_planning_scene": True,
            "publish_geometry_updates": True,
            "publish_state_updates": True,
            "publish_transforms_updates": True,
        }],
    )
    initial_joint_positions_config = yaml.safe_load((ludo_config_directory / "initial_positions.yaml").read_text())
    home_joint_radians = initial_joint_positions_config["joint_trajectory_executor"]["ros__parameters"]["home"]
    game_player_node = launch_ros.actions.Node(
        package="ludo_player", executable="ludo_player_node", output="screen",
        additional_env=game_player_environment(context, ludo_config_directory),
        parameters=[str(ludo_config_directory / "motion_safety.yaml"),
                    moveit_parameters, {"default_joint_positions": home_joint_radians,
                                    "apply_joint_calibration": mock_hardware_setting == "false",
                                    "joint_calibration_yaml": launch_ros.parameter_descriptions.ParameterValue(
                                        launch.substitutions.LaunchConfiguration("joint_calibration_yaml"), value_type=str),
                                    "bowl_yaml": launch_ros.parameter_descriptions.ParameterValue(
                                        launch.substitutions.LaunchConfiguration("bowl_yaml"), value_type=str)}],
    )
    rviz_node = launch_ros.actions.Node(
        package="rviz2", executable="rviz2", output="screen",
        arguments=["-d", str(ludo_config_directory / "ludo_player.rviz")], parameters=[robot_description_parameters],
        condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration("rviz")),
    )

    if mock_hardware_setting == "false":
        # Use the vendor model/controllers with temperature included in normal sensor feedback.
        # Keep its stock model/TF separate from our padded gripper model.
        hardware_bringup_action = launch.actions.GroupAction([
            # The vendor spawner forwards this file to the arm controller.
            launch_ros.actions.SetParametersFromFile(str(ludo_config_directory / "arm_controller.yaml")),
            launch_ros.actions.SetRemap(src="robot_state_publisher:/robot_description", dst="/bringup/robot_description"),
            launch_ros.actions.SetRemap(src="controller_manager:/robot_description", dst="/bringup/robot_description"),
            launch_ros.actions.SetRemap(src="robot_state_publisher:/tf", dst="/bringup/tf"),
            launch_ros.actions.SetRemap(src="robot_state_publisher:/tf_static", dst="/bringup/tf_static"),
            *real_hardware_actions(context, ludo_config_directory, bringup_config_directory),
        ], scoped=False)
        return [hardware_bringup_action, state_publisher_node, move_group_node, game_player_node, rviz_node]
    else:  # Simulation starts its controllers before MoveIt and the game.

        def controllers_ready(controller_exit_event, context):
            if controller_exit_event.returncode == 0:
                return [move_group_node, game_player_node, rviz_node]
            else:  # Controller startup failed; stop the launch.
                return [launch.actions.EmitEvent(event=launch.events.Shutdown(reason="Robot controllers failed"))]

        return [
            state_publisher_node,
            controller_manager_node,
            launch.actions.RegisterEventHandler(launch.event_handlers.OnProcessExit(
                target_action=controller_spawner_node, on_exit=controllers_ready)),
            controller_spawner_node,
        ]


def generate_launch_description():
    return launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument("bowl_yaml", default_value="",
                                            description="Bowl YAML path; empty uses the workspace setup file."),
        launch.actions.DeclareLaunchArgument("joint_calibration_yaml", default_value="",
                                            description="C++ joint calibration YAML; empty uses the workspace file."),
        launch.actions.DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        launch.actions.DeclareLaunchArgument("port_name", default_value="/dev/ttyUSB0",
                                            description="Serial port for the real robot."),
        launch.actions.DeclareLaunchArgument("init_position", default_value="true", choices=["true", "false"],
                                            description="Run the configured startup pose for the real arm."),
        launch.actions.OpaqueFunction(function=launch_robot),
    ])
