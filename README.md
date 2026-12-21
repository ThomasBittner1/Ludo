# Ludo Robot

A robot that plays a physical game of Ludo (Mensch ärgere dich nicht), using
cameras to observe the game and an OpenMANIPULATOR-X arm to roll the dice and
move the pieces.

<table>
  <tr>
    <td><img src="docs/images/pickup.gif" alt="Robot arm picking up a Ludo piece"></td>
    <td><img src="docs/images/piece-transfer.gif" alt="Robot arm moving a red piece among other Ludo pieces"></td>
    <td><img src="docs/images/dice-roll-20261221-084641.gif" alt="Robot arm rolling the dice in the bowl"></td>
  </tr>
</table>

For a longer look at the robot in action, watch the [full 8 hour recording](https://youtu.be/nlcdPP8uYx0)
from the [endurance test](#8-hour-endurance-test) further below.

The project combines computer vision, robot motion planning, calibration, and
custom gripper hardware. Python handles perception and game control; C++ handles
motion planning and execution through ROS 2 and MoveIt 2.


- [Locating the pieces](#locating-the-pieces)
- [Classifying the dice](#classifying-the-dice)
- [Kinematics](#kinematics)
- [ROS 2 - MoveIt](#ros-2---moveit)
- [Robot Calibration](#robot-calibration)
- [Custom Gripper](#custom-gripper)
- [Finding the right Dice Bowl](#finding-the-right-dice-bowl)
- [Game Flow and Rules](#game-flow-and-rules)
- [8-hour endurance test](#8-hour-endurance-test)
- [Hardware and software](#hardware-and-software)
- [Installation](#installation)
- [License and attribution](#license-and-attribution)


## Locating the pieces

The pieces are located using classical computer vision techniques, without machine learning or deep learning.

[<img src="docs/images/piece-calibration.png" width="50%" alt="First saved board image with all piece calibration overlays enabled: contours, mirror axes, bounding boxes, base edges, height midpoints, dimensions, and detected and tracked base centers">](docs/images/piece-calibration.png)

Piece detection follows these steps:

[<img src="docs/images/piece-detection-stages.png" width="50%" alt="Three stages of piece detection, connected by arrows: contours, mirror axes, and estimated base centers">](docs/images/piece-detection-stages.png)

1. **Contours:** HSV and/or LAB color thresholds isolate the pieces from the
   background, producing a contour around each piece.
2. **Mirror axes:** a C++ tool estimates each piece's symmetry line from its contour.
3. **Base centers:** these lines help estimate where each piece meets the board,
   providing the position used for pickup.

### Handling special cases

Piece detection is generally relatively reliable, but shadows can have colors similar to the
pieces themselves. This can cause nearby pieces to merge into a single detected
contour. When a contour's area exceeds a threshold, additional logic identifies
the board field centers enclosed by that contour and uses them as piece positions:

[<img src="docs/images/merged-piece-contours.png" width="14%" alt="Red pieces with merged contours and detected field centers">](docs/images/merged-piece-contours.png)

### Finding base points relative to the robot

The red arrows in the image below point to the four ArUco markers, the black-and-white
square patterns around the board. Their positions relative to the robot are known, so their detected
image corners and the camera calibration let OpenCV's `solvePnP()` calculate the camera's position 
and orientation relative to the robot. Each detected base-center pixel is corrected for 
lens distortion and converted into a viewing ray in robot coordinates. Intersecting that 
ray with the board plane at its known height gives the piece's base position in metres 
relative to the robot.

[<img src="docs/images/board-top-aruco-arrows.png" width="50%" alt="Top view of the Ludo board with red arrows pointing to the four ArUco markers">](docs/images/board-top-aruco-arrows.png)

#### Handling different lighting situations throughout the day
There's a lot of parameters involved for all the steps shown above.

[<img src="docs/images/piece-calibration-parameters.png" width="50%" alt="Piece calibration controls for HSV and LAB color ranges, mask groups, and mask visibility">](docs/images/piece-calibration-parameters.png)

To find the best values that work with most lighting situations, the game can store images at it plays throughout the day.
In board_calibrate.py there's a slider that can slide through those images, so when you make some changes to fix 
the detections in certain image, you can immediately check the other situations if it's still holding up.


## Classifying the dice

Mapping the dice's position to robot coordinates uses a similar ArUco and
projection setup as for the pieces, but detecting the dice itself is simpler.
First, HSV color thresholds identify its yellow body, outlined in light blue.
Hough circle detection then finds the dark pips inside it, shown in red:

[<img src="docs/images/dice-classification.png" width="25%" alt="Dice classification detecting four pips, with the dice outline and pip circles overlaid">](docs/images/dice-classification.png)

The dice's center, shown as a blue dot, is estimated from the median X and Y
coordinates of the detected pip centers.

Although the detection is relatively simple, reading the dice quickly and reliably
required careful timing. With the current settings, the yellow blob must remain
stable within a configured tolerance for 150 ms before pip detection begins.
The detected pip count must then remain the same across fresh camera frames for
100 ms. Only after both checks pass is the result accepted for selecting the
next piece move. Both intervals can be adjusted in the calibration settings.


## Kinematics

In most of the code we deal with position of the grasp point of the gripper, it's that red-green-blue matrix symbol in this image:

<img src="docs/images/grasp-point.png" width="30%" alt="Gripper grasp point marked in green in RViz">  

But the information we pass to ROS 2 MoveIt is just joint angles. (Joints are the
movable connections between the robot arm's sections, similar to a shoulder,
elbow, or wrist. Each joint angle describes how far one section is rotated
relative to the section it connects to.)  
The C++ inverse-kinematics code calculates the robot’s joint angles from the desired grasp position and gripper tilt, 
using trigonometry such as the law of cosines.  
Gripper tilt is the angle of how much we want the gripper to be rotated. A value of 0 would make it just rotate downwards.  

<img src="docs/images/gripping_no_tilt.jpg" width="30%" alt="Gripper pointing downwards with no tilt">  

Ideally we would always want to just rotate it downwards, however the robot arm is not long enough to reach the furthest away
pieces by having the gripper rotated downwards. It needs to bend forward:   

<img src="docs/images/gripping_bend_forward.jpg" width="30%" alt="Gripper bending forward to reach distant pieces">  

To pickup pieces that are closer to the robot, it cannot be rotated too much otherwise the arm could collide with itself.  
The next problem is that when he picks up a piece, the tilt has to be as similar as possible to where he places the same piece. 
If those tilt values are too different, the placing would get so unstable to a point that a piece might fall over right away.  
So there's some logic in the Python code that finds the best common tilt value with the least amount of error.

<img src="docs/images/moving-far.gif" alt="Robot arm moving a piece across the board">

In the worst case, if the robot cannot find a common tilt for pickup and placement,
it tries to rearrange the pieces to keep the game going without stopping.

The startup tilt tables also check for self-collisions within 75 mm of the shoulder
axis, covering field 45 and closer positions. These checks use the open and closed
piece-gripper poses. Positions between near-base table samples use the overlap of
both neighboring ranges. MoveIt still checks the full scene when planning each movement.


## ROS 2 - MoveIt

MoveIt Task Constructor divides each task into stages, such as approaching the
target, opening the gripper, picking up, lifting, transferring, releasing, and
returning home. Each stage can have its own speed and precision settings,
collision geometry, and motion constraints. Very tight precision tolerances can
lead to long waits for a movement to be considered complete.

The Python code calls ROS 2 services implemented in C++ to move pieces and roll
the dice. Each task has separate planning and execution services, allowing the
next task to be planned while the robot is still moving.

Planning can take several seconds, so the robot plans the next dice roll while
moving a piece. During the dice roll, it prepares piece-move plans for each
possible outcome. Once the dice has settled and the pips have been counted, it
selects the matching plan and executes it.


### Avoiding Piece Obstacles

To avoid collisions with surrounding pieces, each detected piece is represented
as a cylinder in the MoveIt planning scene. These are the red, blue, green, and
yellow cylinders in the RViz screenshot below.

The cylinder radii change between stages. During a slow pickup, smaller radii
allow the gripper to reach pieces in crowded areas. During faster transfers,
larger radii provide more clearance to account for the physical robot deviating
slightly from the planned path.

MoveIt Task Constructor's `Fallbacks` containers try alternative routes and
progressively smaller radii when planning fails. This balances keeping clearance
around the pieces with avoiding planning failures caused by small overlaps in the
simplified collision model.

Tracking the planned path during fast movements was a particular challenge with
this roughly $1,500 robot. Early on, in about one out of every 100 larger moves,
the robot sagged enough to make contact with the board and drop the piece it was
holding. A higher-end robot might have made this easier. To provide more
clearance, I added a temporary virtual collision floor beneath the transfer
route, shown as the dark blue surface in the screenshot. Its position and
orientation are calculated from the carried piece's
poses at the start and end of the transfer, keeping planned paths from dipping
too low.

Occasionally, MoveIt also produced paths that took the gripper far away before
returning to the destination. I added position constraints that keep the grasp
point within a bounded region around the pickup and destination positions,
limiting these unnecessary detours. The transparent green box in the screenshot
shows this allowed region for the grasp point.


[<img src="docs/images/rviz-piece-obstacles.png" width="50%" alt="RViz scene showing colored piece collision cylinders, the transparent green constraint box, and the dark blue transfer floor">](docs/images/rviz-piece-obstacles.png)

### Handling the Dice Bowl Collisions

In [dice_calibrate.py](game/dice_calibrate.py), I define the bowl's rim using four
control points and a known height. 

[<img src="docs/images/dice-bowl-rim.png" width="50%" alt="Dice bowl rim outlined in the calibration tool">](docs/images/dice-bowl-rim.png)


The C++ code uses this outline to build the bowl's collision geometry for MoveIt:

[<img src="docs/images/rviz-bowl.png" width="50%" alt="Dice bowl collision geometry shown in RViz">](docs/images/rviz-bowl.png)

The RViz model in the image above has vertical walls and leaves out the real bowl's inward
curve near the base. This lets the planner approach the dice near the edge, while
the flexible gripper pads bend against the actual bowl surface during pickup.
The collision model does not simulate that bending. More details are in
[Finding the right Dice Bowl](#finding-the-right-dice-bowl).

The tall extension on the right side of the image is a virtual collision wall
that helps keep the gripper over the bowl while carrying the dice. It is a
precaution to prevent the dice from falling outside the bowl if the gripper
accidentally drops it.

## Robot Calibration
Ideally, the physical robot would match its mathematical model and simulation.
In this setup, I observed grasp-position errors of up to 5 mm compared with the
nominal position shown in RViz. The errors were mainly vertical, consistent with
mechanical sag under gravity, with some horizontal deviation as well.

The required joint corrections also vary across the workspace. An offset that
works near the robot may not work farther away, so a single set of joint offsets
is insufficient for all positions on the board and around the bowl.

I use [board_calibrate.py](game/board_calibrate.py), which also handles piece-color
calibration, to adjust and save joint offsets at selected board positions.
Pressing `J` shows the joint offsets map:

[<img src="docs/images/joint-offsets-map.png" width="50%" alt="Board calibration joint offsets map with calibration points, connecting triangles, and joint-angle offsets">](docs/images/joint-offsets-map.png)

The tool stores each calibration point and its four joint-angle offsets, then
builds a mesh from the points' XY coordinates using Delaunay triangulation
(`scipy.spatial.Delaunay`). It saves the samples and mesh to
[`src/ludo_player/config/joint_calibration.yaml`](src/ludo_player/config/joint_calibration.yaml).
The C++ ROS 2 node reads this file and interpolates each joint's offset using
barycentric weights inside the mesh triangles. Outside the mesh, it interpolates
along the nearest boundary edge.

The planning services use nominal joint angles, which are the angles in the robot model before
joint calibration offsets are applied. Before executing a trajectory, the C++ execution
layer adds the position-dependent offsets to its arm joint positions to produce motor
angles, which are the coordinates used to command the motors and read their feedback.

This keeps motion planning, collision checking, and constraints consistent with the
nominal robot model. It also means that feedback from the motors must be converted
back to nominal angles for MoveIt and RViz to use the same coordinates as the planner.

The [launch file](src/ludo_player/launch/robot.launch.py) routes raw joint feedback to
`/motor/joint_states`. The C++ [joint coordinate converter](src/ludo_player/src/joint_coordinate_converter.cpp)
iteratively removes the arm calibration offsets and publishes the resulting nominal
joint states on `/joint_states`. This conversion is iterative because the offsets
depend on the grasp position calculated from the nominal joint angles.

## Custom Gripper

<img src="docs/images/custom-gripper.jpg" width="50%" alt="Custom gripper pads with rubber gripping surfaces">

The default OpenMANIPULATOR-X robot has a few issues for this setup:

- The fingers are too wide: picking up or placing a piece can cause collisions with surrounding pieces.
- The arm cannot reach pieces that are too far away.
- The gripper cannot pick up the dice when it is near the edge of the bowl.

So I needed to design an extra part that addresses these issues and can handle both pieces and dice.

- It needed to be longer to reach pieces farther away.
- It needed to be narrow enough to handle pieces in crowded areas, but wide enough to grip the dice.
- It needed to be somewhat flexible to pick up the dice near the bowl's edge, while still being strong enough to hold it.

This is the model I ended up with:

<img src="docs/images/gripper-pad.png" width="50%" alt="Rendering of the custom gripper pad's stepped profile and recessed mounting hole">

I used AI to create the custom gripper pads because I had no CAD experience at
the time. Then I sent the STL file to a print shop and asked for the pads to be
printed in TPU so they could bend against the bowl while still holding the dice
securely.

The next issue was that the pads were too slippery. The dice slipped out in almost
50% of pickup attempts. To solve that, I cut pieces from a rubber glove and stuck
them onto the gripper pads using a double-sided tape.

This worked surprisingly well - since then, I haven't observed a single case where
the dice slipped from the gripper after pickup.


## Finding the right Dice Bowl

A flat surface would make the dice easy to pick up, but it would often roll out of
reach. I needed a bowl with sides high enough to keep the dice from bouncing out,
but low enough to let the gripper reach it, even near the edge.

With a suitable bowl shape and flexible gripper pads, the robot could pick up the
dice even when it rested against the bowl's edge. The simplified collision model
also helps make this approach possible, as described in
[Handling the Dice Bowl Collisions](#handling-the-dice-bowl-collisions).


## Game Flow and Rules

The game runs through a state machine defined mainly in [game.py](game/game.py).
Its states are:

| State | Purpose |
| --- | --- |
| `not_initialized` | Wait for the board observations and robot readiness needed to initialize the game. |
| `fixing_pieces` | Check piece placement and center displaced pieces on their assigned fields. |
| `resetting_game` | Return pieces to their home fields for a new game. |
| `rolling_dice` | Plan and execute a dice roll. |
| `checking_dice` | Wait for a stable pip count, verify the board, and select the matching piece-move plan. |
| `moving_piece` | Execute the selected move, including returning any captured piece home. |
| `game_over` | Prepare to reset the board and start the next game automatically. |

A normal turn proceeds from rolling the dice to checking its value, moving a
piece, and verifying or correcting the placement. If no legal move is available,
the turn ends without moving a piece.

I adjusted two rules to keep games shorter:

- **Leaving home:** when a player has no pieces on the main path, any roll allows
  a home piece to enter at that player's start field. Otherwise, a six is required
  to bring another piece out, and the start field must not contain one of the
  player's own pieces. A six also grants another roll, provided the player has
  not finished all four pieces.
- **Finishing:** once a piece has traveled far enough around the main path for
  its roll to reach or pass its own start field, it moves directly into the first
  free field in its finish area. An exact roll is not required, and finished
  pieces do not move again.

These adjustments reduce the number of rolls that produce no movement and keep
the physical game from taking too long.



## 8-hour endurance test

Here's the full recording of the endurance test, lasting 8 hours, 6 minutes, 21 seconds:
https://youtu.be/nlcdPP8uYx0

The robot completed **1 game**, rolled the dice **784 times**, and performed
**884 piece transfers**. Motor temperatures ranged from **28 to 51 °C**.

![Motor temperatures over the session: one-minute averages with shaded minimum–maximum ranges](docs/images/motor-temperatures.png)

Visual inspection of the saved dice readings found **no incorrect pip counts**.
The saved images below show the readings grouped by pip count for visual verification:

[<img src="docs/images/dice-check-1.png" width="80" alt="Dice rolls showing 1 pip">](docs/images/dice-check-1.png)
[<img src="docs/images/dice-check-2.png" width="80" alt="Dice rolls showing 2 pips">](docs/images/dice-check-2.png)
[<img src="docs/images/dice-check-3.png" width="80" alt="Dice rolls showing 3 pips">](docs/images/dice-check-3.png)
[<img src="docs/images/dice-check-4.png" width="80" alt="Dice rolls showing 4 pips">](docs/images/dice-check-4.png)
[<img src="docs/images/dice-check-5.png" width="80" alt="Dice rolls showing 5 pips">](docs/images/dice-check-5.png)
[<img src="docs/images/dice-check-6.png" width="80" alt="Dice rolls showing 6 pips">](docs/images/dice-check-6.png)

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


## Installation

The supported development platform is **Ubuntu 24.04, x86_64, Python 3.12,
and ROS 2 Jazzy**. Start with the
[official ROS 2 Jazzy Debian installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
including the ROS apt repository.
Then run the setup script from this folder to install dependencies and build the project:

```bash
./setup.sh
```

It does:

1. Sources ROS 2 Jazzy and installs the Ubuntu build tools, Python headers/venv,
   OpenCV development libraries, FFmpeg, GStreamer playback codecs, colcon, and the listed ROS packages.
   This phase uses `sudo apt-get` and `rosdep`.
2. Checks the required [robot-definition fix](#robot-definition-fix-17-mm-base-offset).
   If it is missing, apply the fix below and rerun setup.
3. Creates `game/.venv` if needed and installs the exact versions in
   [`game/requirements.txt`](game/requirements.txt).
4. Configures and builds the mandatory C++/pybind11 piece-detection helper with
   that venv's interpreter.
5. Builds the `ludo_player` ROS package with colcon and sources the result.
6. Checks the pip dependencies, imports the ROS messages and vision libraries,
   verifies ArUco support, and calls the native geometry helper with NumPy data.

### Robot definition fix: 17 mm base offset

For this physical setup, `joint1` must connect `link1` to `link2` with the following
origin, in metres:

```xml
<origin xyz="0.012 0.0 0.017" rpy="0 0 0"/>
```

Both the planning model and the real-hardware description include this vendor
arm file. Its origin must include the 17 mm vertical offset before camera mapping
and joint calibration. Do not add another 17 mm offset to the world frame.

If setup reports the uncorrected origin, back up and patch the active package:

```bash
source /opt/ros/jazzy/setup.bash
robot_arm_xacro="$(ros2 pkg prefix --share open_manipulator_description)/urdf/open_manipulator_x/open_manipulator_x_arm.urdf.xacro"
sudo cp -n "$robot_arm_xacro" "$robot_arm_xacro.original"
sudo sed -i \
  's/xyz="0.012 0.0 0.0"/xyz="0.012 0.0 0.017"/' \
  "$robot_arm_xacro"
./setup.sh
```

The backup command preserves an existing `.original` file, and the substitution
leaves an already-corrected origin unchanged. Package updates can replace this
file; setup checks it every time without modifying system files. If the reported
origin differs from both values above, inspect that robot definition before
applying a correction. Restart the robot/MoveIt launch after changing the xacro.

### Version baseline

The Python requirements pin the application and its Qt wheel dependencies. They
are taken from the working game environment, rather than a new resolver run that
could select different NumPy, OpenCV, or Qt releases.

The working native-tool baseline is:

| Component | Version |
| --- | --- |
| Ubuntu | 24.04.5 LTS, x86_64 |
| Python | 3.12.3 |
| GCC | 13.3.0 |
| CMake | 3.28.3 |
| OpenCV C++ development libraries | 4.6.0 |
| Python OpenCV wheel | 5.0.0.93 (`cv2` reports 5.0.0) |
| FFmpeg | 6.1.1 |

The Python wheel and the C++ OpenCV libraries are separate dependencies. The
native helper uses system OpenCV, while Python camera processing uses the pinned
wheel. The setup verification checks that they can be used together.

[`dependencies/ros-jazzy.txt`](dependencies/ros-jazzy.txt) records the working
upstream versions of MoveIt, MTC, ROBOTIS, DYNAMIXEL, and the ROS controllers. It
also supplies the ROS package names for system installation. Setup reports any
version differences from this baseline.

The ROS list is **a recorded baseline, not an apt lockfile**. Jazzy's repositories
replace some older binaries, so the script installs the available Jazzy packages
and does not force unavailable builds or downgrade a working system. Ubuntu
security updates and Debian build revisions are not frozen. For bit-for-bit
reproduction, a separate apt snapshot or container image would be needed.

### Existing MTC overlays

Fresh installations use the official `ros-jazzy-moveit-task-constructor-core`
binary package and its dependencies. There is no need to clone a moving MTC Git
branch. The original development machine used the same MTC 0.1.8 packages extracted
into a separate prefix.

If MTC or another dependency is already supplied by an external overlay, source
that overlay before running setup:

```bash
source /path/to/dependency/install/setup.bash
./setup.sh
```

The game venv stays isolated from system site-packages. Sourcing ROS supplies its
Python modules through `PYTHONPATH`; they are not installed with pip. The pip
consistency check runs separately from apt-managed ROS package metadata.

### Camera configuration

Configure the camera connections and calibrations before starting the game; the
checked-in settings come from the development setup.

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

### Rebuilding and running

Run `./setup.sh` after changing dependencies or native code. If a CMake cache
belongs to another checkout or Python environment, the script reports the build
directory to move aside instead of deleting it automatically.

In each terminal used to run the project:

```bash
source install/setup.bash
```

Start the mock robot:

```bash
ros2 launch ludo_player simulation.launch.py
```

In a second sourced terminal:

```bash
game/.venv/bin/python game/game.py
```

The mock launch replaces the motor hardware; the game still needs its camera
inputs and does not simulate contact physics. For the physical arm, use
`real_robot.launch.py` instead. That launch homes the arm on startup by
default; `init_position:=false` disables startup homing.

FreeCAD editing and Arduino programming are optional workflows. See the
[CAD notes](src/ludo_player/config/meshes/README.txt) and
[LCD guide](arduino_lcd/README.md) for their separate tools and dependencies.

See the [technical guide](src/ludo_player/README.md) for the game state machine,
calibration, planning, and execution details.

## License and attribution

Original project code and custom gripper-pad designs use the
[BSD 3-Clause License](LICENSE).

ROBOTIS-derived gripper meshes and reference geometry retain their
[Apache 2.0 license](src/ludo_player/config/meshes/LICENSE-ROBOTIS.txt).
Their source and modifications are documented in the
[mesh attribution notes](src/ludo_player/config/meshes/README.txt).
