"""Launch the Ludo robot with real DYNAMIXEL hardware, holding its current pose."""

import pathlib

import launch
import launch.actions
import launch.launch_description_sources


def generate_launch_description():
    return launch.LaunchDescription([
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                str(pathlib.Path(__file__).with_name("robot.launch.py"))),
            launch_arguments={"use_mock_hardware": "false"}.items(),
        ),
    ])
