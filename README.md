# Ludo camera and OpenMANIPULATOR-X simulation

Right-click a detected piece in `game.py` and choose **Send** to add a cylinder to
RViz's MoveIt scene. Each Send adds a new piece; there is no update, removal or
pick/place interface. The scene starts with the robot and board, without random
pieces. MoveIt Task Constructor is not needed for this version.

## Build

ROS 2 Jazzy, MoveIt 2, `open_manipulator_description`,
`open_manipulator_moveit_config` and `open_manipulator_bringup` must be installed.
From the workspace root:

```bash
source /opt/ros/jazzy/setup.bash
MAKEFLAGS=-j2 colcon build --symlink-install --executor sequential \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
```

## Run

First terminal:

```bash
source install/setup.bash
ros2 launch ludo_player simulation.launch.py
```

The launch uses mock arm/gripper controllers. `rviz:=false` runs without a window.
Trajectory execution is disabled in MoveIt.

Second terminal:

```bash
source install/setup.bash
game/.venv/bin/python -m pip install -r game/requirements.txt
game/.venv/bin/python game/game.py
```

**Space** pauses/resumes, **T** switches 40%/100%, **M/F/A/P** toggle the mask,
fields, ArUco overlays and pieces, and **Q/Esc** closes the game. Right-click a
piece and choose **Send**. Opening the menu pins the displayed snapshot. Sending
needs a valid ArUco-based position. The game also works without ROS; the status
bar explains when sending is unavailable.

In `game/game.py`, `RECORDING = True` saves raw frames to
`game/captures/recording.mp4`, replacing the previous recording.
`PLAY_FROM_RECORDING = True` loops that file instead of using the camera.
The two flags cannot both be true. Space pauses either mode.

## Scene service

`/add_piece` (`ludo_player/srv/AddPiece`) accepts a base contact point in `world`,
a color, and the numeric `id` displayed beside the piece in the camera preview.
RViz shows that ID above the cylinder. These IDs are indices in the displayed
snapshot; they are not tracked across frames. The server assigns a separate,
unique scene object ID and adds a cylinder, 24 mm tall with a 4 mm radius.
It does not move the robot. Repeated sends create additional pieces.
Restart the full simulation to start with a fresh scene.

ArUco coordinates, the camera preview's XYZ values, and sent positions all use
ROS world coordinates: X forward, Y left, Z up, in metres relative to the robot
base origin. The marker/board plane is at Z=0.001 m.
The cylinder center is raised by half its height above the supplied contact point.

`piece_scene.cpp` creates the board and cylinders. `mtc_node.cpp` now only exposes
`/add_piece` and publishes piece labels; it has no Task Constructor or movement
logic. The launch loads kinematics, joint limits, OMPL and MoveIt controller
defaults directly from `open_manipulator_moveit_config`, and ros2_control defaults
from `open_manipulator_bringup`. No local YAML copies or tuning overrides are
needed for adding pieces to the scene. Mock hardware is selected by the local
robot description; the launch disables trajectory execution and enables robot
and scene publication.

## Robot model

The arm geometry and joints come from the installed `open_manipulator_description`
Xacro. MoveIt arm groups, standard poses and collision exclusions come from the
installed `open_manipulator_moveit_config` SRDF. There is no local copy of the
stock arm definition.

Only the customizations remain local:

- `gripper.xacro`: replacement pads, their geometry and grasp point, and gripper
  opening/closing values.
- `open_manipulator_x.urdf.xacro`: assembles the shared arm and pads, anchors the
  robot to `world`, and defines mock hardware and initial joint positions.
- `open_manipulator_x.srdf.xacro`: a small overlay for the padded gripper group,
  end effector, gripper poses and pad-to-palm collision exclusions.

The launch applies that overlay to the shared SRDF. It also replaces the four
palm mesh references (visual and collision, left and right) with our bare-palm
meshes, so the stock thin pads are not duplicated beneath the replacement pads.
These changes happen in memory; the installed ROBOTIS files are not edited.

Known issue on this machine: the installed `move_group` process logs a crash
during Ctrl+C shutdown; adding pieces works and the new scene node exits cleanly.
