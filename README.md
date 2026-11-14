# Ludo camera and OpenMANIPULATOR-X

Right-click a detected piece in `game.py` and choose **Send** to add its cylinder
and ID to RViz's MoveIt scene. Right-click a target anywhere on the image, then
choose **Move to → piece ID** to have the robot pick up that piece and
place it at the clicked board position. Choose **Move robot to** on a detected
piece to approach it and stop with the gripper open at grasp height.
The scene starts with the robot and board.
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

For the physical robot, run this instead, using its serial port:

```bash
source install/setup.bash
ros2 launch ludo_player real_robot.launch.py port_name:=/dev/ttyUSB0
```

Run one robot launch at a time. The real launch includes the original
`open_manipulator_bringup/open_manipulator_x.launch.py`, which owns the hardware,
controllers and default startup pose (`[0.0, -1.0, 1.0, 0.0]` radians in the
installed vendor configuration). Use `init_position:=false` to skip that motion.
Ludo supplies MoveIt, the scene services and the padded gripper model. The stock
bringup's description/TF topics are scoped under `/bringup` so the custom model
publishes the visible robot transforms. Do not start another bringup alongside it.
Camera menu actions command the physical robot when this launch is running.

For a U2D2/FTDI adapter, set the USB latency timer to 1 ms as recommended in the
[ROBOTIS setup guide](https://docs.robotis.com/docs/systems/openmanipulator_x/quick_start_guide/).
The default 16 ms can cause DYNAMIXEL receive timeouts (`-3001`). With the robot
launch stopped, apply the setting and verify it:

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
cat /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
```

To apply the setting automatically after reconnecting the adapter, install the
vendor's udev rules once:

```bash
ros2 run open_manipulator_bringup om_create_udev_rules
```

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

**Move robot to** adds or updates the clicked piece in the scene, opens the
gripper, approaches 4 cm above its center, lowers to the center, and stops there.
The piece remains on the board; the gripper stays open. No prior **Send** is
needed. This works in both launches.

The top row shows the last successful **Move robot to** grasp target in world
millimetres. X/Y/Z line edits start at zero and specify offsets from that target,
also in millimetres. Valid changes move the robot after a short typing pause.
Edits made during a move are combined into the latest requested position and
sent once the active request finishes. Offsets are absolute relative to the
original target: changing X from 2 to 3 mm moves to original X + 3 mm.
There are no arrow/Page Up/Page Down robot shortcuts.

**save offsets** writes a pair `[board_xy, commanded_xyz]` into
`game/setup/pickup_positions.json`. The first vector is the original camera
position's X/Y on the board plane; the second is the full corrected X/Y/Z grasp
target sent to the adjustment service. All coordinates are in world metres.
The file is a list of these pairs. Saving requires a successfully reached target.
If an existing board position is within 1 cm in 2D, the window asks before
replacing the nearest entry; declining leaves the file unchanged. A new
**Move robot to** resets the offsets to zero. Saved corrections are not yet
applied automatically to future moves.

Offset adjustment leaves the gripper opening and scene pieces unchanged, and
requires the gripper to point down. Collisions between scene pieces and robot
links are ignored during adjustment only. Board and robot self-collision checks
remain active; original collision permissions are restored after success or failure.

The **open** and **close** buttons command the existing gripper controller action
using the configured `piece_open` and `close` targets. The window reports completion or failure;
other robot requests wait until the active request finishes.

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

`/move_robot_to_piece` reuses the `ludo_player/srv/AddPiece` request and response
for a camera piece snapshot. It adds or updates the piece, then moves only the
robot to its grasp center using the existing top-down IK and motion helpers.
The response `center` is the piece center in the scene. Motion requests are
serialized with the other scene requests, and rejected while holding a piece.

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

`/jog_grasp` (`ludo_player/srv/JogGrasp`) accepts an absolute world-coordinate
`target` point in metres. It reuses the existing downward IK and arm planning,
and rejects non-finite or unreachable targets, and requests while holding a piece.

ArUco coordinates, the camera preview's XYZ values, and sent positions all use
ROS world coordinates: X forward, Y left, Z up, in metres relative to the robot
base origin. The marker/board plane is at Z=0.001 m.
The cylinder center is raised by half its height above the supplied contact point.

`ludo_player_node.cpp` starts ROS and registers the five services.
`scene.cpp` manages the board, cylinders, IDs, labels, attachments, and
temporary contact permissions. `piece_mover.cpp` handles arm/gripper planning and
execution. It derives top-down grasp joint targets from the installed arm model
and checks their joint limits and forward kinematics. The launch loads
kinematics, joint limits, OMPL and MoveIt controller
defaults directly from `open_manipulator_moveit_config`, and ros2_control defaults
from `open_manipulator_bringup`. No local YAML copies or tuning overrides are
needed for adding pieces to the scene. The shared `robot.launch.py` starts mock
controllers for simulation or includes the original ROBOTIS bringup for hardware; both enable
trajectory execution and robot/scene publication.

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
  Real hardware is configured entirely by the original ROBOTIS bringup.
- `open_manipulator_x_overrides.srdf.xacro`: a small overlay for the padded gripper group,
  end effector, gripper poses and pad-to-palm collision exclusions.

The launch applies that overlay to the shared SRDF. It also replaces the four
palm mesh references (visual and collision, left and right) with our no-pads
meshes, so the stock thin pads are not duplicated beneath the replacement pads.
These changes happen in memory; the installed ROBOTIS files are not edited.

Known issue on this machine: the installed `move_group` process logs a crash
during Ctrl+C shutdown; adding pieces works and the new scene node exits cleanly.
