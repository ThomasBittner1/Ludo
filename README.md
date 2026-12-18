# Ludo Robot

A robot that plays a physical game of Ludo. It finds the board and colored pieces
in camera images, picks up and drops the die in a bowl, reads the result, and moves
pieces with an OpenMANIPULATOR-X arm. Capturing a piece includes returning the
opponent's piece to its home field before placing the moving piece.

![OpenMANIPULATOR-X moving a blue piece on the Ludo board, beside the dice bowl and LCD](docs/images/ludo-robot.png)

The project combines computer vision, robot motion planning, calibration, and
custom gripper hardware. Python handles perception and game control; C++ handles
motion planning and execution through ROS 2 and MoveIt 2.

## How it works

```text
Board and dice cameras
    ↓
Board pose, piece positions, and stable dice count
    ↓
Game state and legal move selection
    ↓
MoveIt task planning → joint calibration → motor commands
    ↓
Fresh camera observation → verify placement and correct if needed
```

1. **Locate the board and pieces**

   ArUco markers establish the board's location in the image. Camera calibration
   and pose estimation map observations into the robot's coordinate system.
   Color masks and contours separate the pieces. A custom C++ symmetry-fitting
   helper estimates their base centers, rather than treating the center of the
   visible silhouette as the contact point on the board. Matching detections
   across frames maintains piece tracks.

2. **Roll and read the die**

   The arm picks up the die and drops it into the bowl. The dice camera segments
   its yellow body and detects black pips with Hough circles and color filtering.
   The silhouette must stop changing, and the pip count must remain consistent,
   before the game accepts a value. This detector uses classical image processing;
   it does not require a trained model.

3. **Prepare the next move while the robot is busy**

   During the dice roll, the game requests piece plans for the possible outcomes
   using a shared board observation and the expected home start state. Identical
   outcomes share a plan. Once the roll is known, unused requests are cancelled.
   The next dice roll can also be planned while the robot moves a piece.

4. **Plan the complete manipulation**

   MoveIt Task Constructor builds the approach, gripper, pickup, lift, transfer,
   and release stages. Each task has its own planning scene, including the other
   pieces and the carried piece's attachment to the gripper. A position constraint
   bounds the transfer workspace, and a temporary collision floor prevents low
   transfer paths. If the route via a raised destination cannot be planned, a
   direct placement route is tried as a fallback.

5. **Execute and verify**

   The game waits for operation results and fresh observations before advancing.
   It checks the observed board against the expected fields and can correct pieces
   displaced from their field centers. A timer-driven state machine keeps the Qt
   interface responsive while cameras, planning requests, or movements are pending.

## Calibration and mechanical work

Accurate image coordinates alone are not enough to place a piece. The physical
arm also differs from the ideal model used for planning.

The calibration tools save joint-angle corrections at measured board and bowl
locations. A triangulated map interpolates those corrections across the workspace.
MoveIt plans in nominal coordinates; the execution layer converts trajectory
waypoints to motor coordinates. Measured motor feedback is converted back so the
planner and RViz continue to use the same nominal model.

The gripper uses custom pads designed in FreeCAD. The parameterized model exports
printable geometry and updates the robot's visual mesh, collision geometry, and
inertial properties. Editable CAD, STEP, and STL files are in
[`cad/gripper_pad/`](cad/gripper_pad/).

## Calibration and debugging tools

- [`board_calibrate.py`](game/board_calibrate.py) and
  [`dice_calibrate.py`](game/dice_calibrate.py) provide camera overlays, detector
  controls, and joint-offset calibration. Saved-image modes allow visual inspection
  without connecting to the robot.
- [`monitor.py`](game/monitor.py) shows motor currents and temperatures and opens
  recorded session data. Sessions combine camera video with timestamped telemetry
  and game events, making it possible to review a failed move afterward.
- RViz shows the robot, collision objects, carried pieces, and the permitted
  transfer region. Execution checks feedback freshness, trajectory results, and
  start/goal tolerances; a current watchdog stops sustained overcurrent.
- An optional Arduino UNO and 20×4 LCD show the current player, game phase, and
  dice value. Its connection and display animations run outside the game loop.

## Difficulties and current limitations

- **Finding the actual pickup point:** perspective, highlights, overlapping
  contours, and the shape of the pieces make a silhouette center an unreliable
  grasp target. Base-center estimation and interactive calibration address this,
  but color ranges still depend on the pieces and lighting.
- **Keeping geometry consistent:** camera mapping, nominal robot coordinates,
  motor corrections, and attached collision objects must agree throughout a move.
  The calibration files describe this particular physical setup and need adjustment
  for another robot, board, or camera arrangement.
- **Planning latency:** advance planning avoids some idle time, but difficult
  collision scenes and failed routes can still take time to solve. Distinct
  planning requests currently run one at a time.
- **Project scope:** this is a developing tabletop prototype. Move selection uses
  simple preferences among legal moves and a configurable Ludo rule variant.
  The mock launch exercises the ROS interfaces without simulating contact physics.

## Hardware and software

- ROBOTIS OpenMANIPULATOR-X: four arm joints and a separate gripper.
- Two iPhone MJPEG camera views for the board and dice bowl; an additional DJI USB
  camera is used for session monitoring.
- Custom board with ArUco markers, dice bowl, and gripper pads.
- Ubuntu 24.04, ROS 2 Jazzy, MoveIt 2, MoveIt Task Constructor, OMPL, and
  `ros2_control`.
- Python, OpenCV, NumPy, SciPy, PyQt5, and a C++17/pybind11 vision helper.
- FreeCAD for editing the pads; Arduino and LCD are optional.
- FFmpeg for recording the DJI monitoring video.

## Build and run

Install and source ROS 2 Jazzy, MoveIt 2, MoveIt Task Constructor, and the ROBOTIS
OpenMANIPULATOR description, MoveIt configuration, and bringup packages first.
MoveIt Task Constructor may be supplied by a separate sourced workspace. The
native vision helper also needs CMake, a C++17 compiler, Python development headers,
and OpenCV development libraries (`libopencv-dev` on Ubuntu).

From the repository root, in that ROS environment:

```bash
colcon build --symlink-install --packages-select ludo_player
source install/setup.bash

python3 -m venv --system-site-packages game/.venv
game/.venv/bin/python -m pip install -r game/requirements.txt

cmake -S game/cpp -B build/piece_symmetry \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/game/.venv/bin/python"
cmake --build build/piece_symmetry --parallel 2
```

The native helper is required by piece detection. Configure the local camera
connections and calibrations before starting the game; the checked-in settings
come from the development setup.

For camera streams requiring HTTP authentication, create the ignored local
credential file and enter the camera's username and password there:

```bash
cp game/config/camera_credentials.example.json game/config/camera_credentials.local.json
chmod 600 game/config/camera_credentials.local.json
```

Both camera views use this file. If it is absent or both values are blank, the
application connects without authentication. Camera stream URLs are configured in
[`board_window.py`](game/camera/board_window.py) and
[`dice_window.py`](game/camera/dice_window.py).

Start the mock robot and RViz:

```bash
ros2 launch ludo_player simulation.launch.py
```

In another terminal with the same ROS environment and `install/setup.bash` sourced:

```bash
game/.venv/bin/python game/game.py
```

The mock launch replaces the motor hardware; the game still needs its camera
inputs. For the physical arm, use `real_robot.launch.py` instead. That launch
homes the arm on startup by default; `init_position:=false` disables startup
homing.

See the [technical guide](src/ludo_player/README.md) for the game state machine,
calibration, planning, and execution details, and the
[LCD guide](arduino_lcd/README.md) for wiring and firmware setup.
