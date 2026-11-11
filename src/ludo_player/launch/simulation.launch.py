"""Launch MoveIt, RViz and OpenMANIPULATOR-X with simulated controllers."""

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
import xacro
import yaml


def robot_descriptions(config, robot_config):
    robot = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(config / "open_manipulator_x.urdf.xacro")).toxml())
    # The vendor arm macro has no argument for replacing its palm meshes.
    for side in ("left", "right"):
        for mesh in robot.findall(f"link[@name='gripper_{side}_link']/*/geometry/mesh"):
            mesh.set("filename", f"package://ludo_player/config/meshes/gripper_{side}_palm_bare.stl")

    semantic = xml.etree.ElementTree.parse(robot_config / "open_manipulator_x.srdf").getroot()
    # Replace the vendor's arm end-effector entry with our padded gripper.
    for end_effector in semantic.findall("end_effector"):
        semantic.remove(end_effector)
    overrides = xml.etree.ElementTree.fromstring(
        xacro.process_file(str(config / "open_manipulator_x.srdf.xacro")).toxml())
    for override in overrides:
        # Named groups/postures replace shared entries; collision pairs are added.
        for existing in semantic.findall(override.tag):
            if override.get("name") is not None and existing.get("name") == override.get("name"):
                semantic.remove(existing)
        semantic.append(override)
    return {
        "robot_description": xml.etree.ElementTree.tostring(robot, encoding="unicode"),
        "robot_description_semantic": xml.etree.ElementTree.tostring(semantic, encoding="unicode"),
    }


def launch_setup(context):
    config = pathlib.Path(ament_index_python.packages.get_package_share_directory("ludo_player")) / "config"
    moveit_config = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_moveit_config")) / "config"
    robot_config = moveit_config / "open_manipulator_x"
    controller_config = pathlib.Path(
        ament_index_python.packages.get_package_share_directory("open_manipulator_bringup")
    ) / "config" / "open_manipulator_x" / "hardware_controller_manager.yaml"

    def load_yaml(path):
        return yaml.safe_load(path.read_text())

    descriptions = {
        **robot_descriptions(config, robot_config),
        "robot_description_kinematics": load_yaml(robot_config / "kinematics.yaml"),
    }
    configuration = {
        **descriptions,
        "robot_description_planning": load_yaml(robot_config / "joint_limits.yaml"),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": load_yaml(moveit_config / "ompl_planning.yaml"),
        **load_yaml(robot_config / "moveit_controllers.yaml"),
    }
    state_publisher = launch_ros.actions.Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="screen",
        parameters=[{"robot_description": descriptions["robot_description"]}],
    )
    control = launch_ros.actions.Node(
        package="controller_manager", executable="ros2_control_node", output="screen",
        parameters=[str(controller_config)],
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
    player = launch_ros.actions.Node(
        package="ludo_player", executable="ludo_player_node", output="screen", parameters=[configuration],
    )
    rviz = launch_ros.actions.Node(
        package="rviz2", executable="rviz2", output="screen",
        arguments=["-d", str(config / "ludo_player.rviz")], parameters=[descriptions],
        condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration("rviz")),
    )

    def controllers_ready(event, context):
        if event.returncode != 0:
            return [launch.actions.EmitEvent(event=launch.events.Shutdown(reason="Mock controllers failed"))]
        return [move_group, player, rviz]

    shutdown_handlers = [launch.actions.RegisterEventHandler(launch.event_handlers.OnProcessExit(
        target_action=node,
        on_exit=[launch.actions.EmitEvent(event=launch.events.Shutdown(reason="Simulation node stopped"))],
    )) for node in (control, move_group, player)]
    return [*shutdown_handlers, state_publisher, control,
            launch.actions.RegisterEventHandler(launch.event_handlers.OnProcessExit(
                target_action=spawner, on_exit=controllers_ready)), spawner]


def generate_launch_description():
    return launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        launch.actions.OpaqueFunction(function=launch_setup),
    ])
