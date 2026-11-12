# Ludo camera and OpenMANIPULATOR-X simulation

Right-click a detected piece in `game.py` and choose **Send** to add its cylinder
and ID to RViz's MoveIt scene. Right-click a target anywhere on the image, then
choose **Move to → piece ID** to have the simulated robot pick up that piece and
place it at the clicked board position. The scene starts with the robot and board.
Motion uses MoveIt's arm and gripper interfaces; MoveIt Task Constructor is not required.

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

The launch uses mock arm/gripper controllers and enables trajectory execution in
MoveIt. `rviz:=false` runs without a window.

Second terminal:

```bash
source install/setup.bash
game/.venv/bin/python -m pip install -r game/requirements.txt
game/.venv/bin/python game/game.py
```

**Space** pauses/resumes, **T** switches 40%/100%, **M/F/A/P** toggle the mask,
fields, ArUco overlays and pieces, and **Q/Esc** closes the game. Right-click a
piece and choose **Send**. Right-click anywhere on the image to see the clicked
board coordinates and a **Move to** submenu listing the IDs currently in the scene.
The menu pins the displayed snapshot. Click coordinates account for the mirrored
preview and both zoom levels. Sending and moving need a valid ArUco-based pose;
pose estimation continues when the overlays are hidden. The game also works
without ROS; the status bar explains when scene requests are unavailable.

In `game/game.py`, `RECORDING = True` saves raw frames to
`game/captures/recording.mp4`, replacing the previous recording.
`PLAY_FROM_RECORDING = True` loops that file instead of using the camera.
The two flags cannot both be true. Space pauses either mode.

## Scene service

`/add_piece` (`ludo_player/srv/AddPiece`) accepts a base contact point in `world`,
a color, and the numeric `id` displayed beside the piece in the camera preview.
RViz shows that ID above the cylinder. These IDs are indices in the displayed
snapshot; they are not tracked across frames. Scene object `ludo_piece_<id>` is
a cylinder, 24 mm tall with a 4 mm radius. Sending the same ID again updates that
piece rather than creating an ambiguous duplicate. `/add_piece` does not move the robot.
Restart the full simulation to start with a fresh scene.

`/get_pieces` (`ludo_player/srv/GetPieces`) returns the available numeric IDs.
The game refreshes this list, including after reconnecting to an existing scene.

`/move_piece` (`ludo_player/srv/MovePiece`) accepts an existing numeric `id` and a
new base contact point in `world`. It opens the gripper, approaches and grips the
piece, lifts it, carries it to the target, places it, and retracts. The cylinder
and label follow the gripper while held. Targets outside the board, outside the
arm's reach, or occupied by another piece are rejected. MoveIt checks motion plans
against the scene. Contact between the selected piece and the gripper or board
is allowed during the corresponding grasp/place stages and restored afterwards.
Move requests are rejected whenever the robot is already holding a piece,
including requests for that same ID. If a stage fails while a piece is held,
restart the full simulation before making another move request.

ArUco coordinates, the camera preview's XYZ values, and sent positions all use
ROS world coordinates: X forward, Y left, Z up, in metres relative to the robot
base origin. The marker/board plane is at Z=0.001 m.
The cylinder center is raised by half its height above the supplied contact point.

`ludo_player_node.cpp` starts ROS and registers the three services.
`scene.cpp` manages the board, cylinders, IDs, labels, attachments, and
temporary contact permissions. `piece_mover.cpp` handles arm/gripper planning and
execution. It derives top-down grasp joint targets from the installed arm model
and checks their joint limits and forward kinematics. The launch loads
kinematics, joint limits, OMPL and MoveIt controller
defaults directly from `open_manipulator_moveit_config`, and ros2_control defaults
from `open_manipulator_bringup`. No local YAML copies or tuning overrides are
needed for adding pieces to the scene. Mock hardware is selected by the local
robot description; the launch enables trajectory execution and robot/scene publication.

## Robot model

The arm geometry and joints come from the installed `open_manipulator_description`
Xacro. MoveIt arm groups, standard poses and collision exclusions come from the
installed `open_manipulator_moveit_config` SRDF. There is no local copy of the
stock arm definition.

Only the customizations remain local:

- `gripper.xacro`: replacement pads, their geometry and grasp point, and gripper
  opening/closing values.
- `ludo_robot.urdf.xacro`: assembles the shared arm and pads, anchors the
  robot to `world`, and defines mock hardware and initial joint positions.
- `open_manipulator_x_overrides.srdf.xacro`: a small overlay for the padded gripper group,
  end effector, gripper poses and pad-to-palm collision exclusions.

The launch applies that overlay to the shared SRDF. It also replaces the four
palm mesh references (visual and collision, left and right) with our bare-palm
meshes, so the stock thin pads are not duplicated beneath the replacement pads.
These changes happen in memory; the installed ROBOTIS files are not edited.

Known issue on this machine: the installed `move_group` process logs a crash
during Ctrl+C shutdown; adding pieces works and the new scene node exits cleanly.
