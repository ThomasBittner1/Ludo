# Ludo Robot

A robot that plays a physical game of Ludo (Mensch ärgere dich nicht). It finds the board and colored pieces
in camera images, picks up and drops the die in a bowl, reads the result, and then moves the
pieces with an OpenMANIPULATOR-X arm. 

**Contents**

- [Overview](#overview)
- [Locating the pieces](#locating-the-pieces)
- [Classifying the dice](#classifying-the-dice)
- [Kinematics](#kinematics)
- [Ros2 - MoveIt](#ros2---moveit)
- [Robot Calibration](#robot-calibration)
- [Custom Gripper](#custom-gripper)
- [The Dice Bowl](#the-dice-bowl)
- [Calibration and debugging tools](#calibration-and-debugging-tools)
- [Difficulties and current limitations](#difficulties-and-current-limitations)
- [Hardware and software](#hardware-and-software)
- [Build and run](#build-and-run)
- [License and attribution](#license-and-attribution)

[mp4 link]

Here's a full video him playing 8 hours, 5 minutes, 58 seconds:
[youtube video]

He did **2** completed games, rolled the dice **789** times, and did **880** completed piece transfers. 
Motor temperatures where **36–51 °C** overall.
![Motor temperatures over the session: one-minute averages with shaded minimum–maximum ranges](docs/images/motor-temperatures.png)

Dice pip count readings was 100 % correct. To verify this, those images got created that can be easily checked by human eye:

[<img src="docs/images/dice-check-1.png" width="120" alt="Dice rolls showing 1 pip">](docs/images/dice-check-1.png)
[<img src="docs/images/dice-check-2.png" width="120" alt="Dice rolls showing 2 pips">](docs/images/dice-check-2.png)
[<img src="docs/images/dice-check-3.png" width="120" alt="Dice rolls showing 3 pips">](docs/images/dice-check-3.png)
[<img src="docs/images/dice-check-4.png" width="120" alt="Dice rolls showing 4 pips">](docs/images/dice-check-4.png)
[<img src="docs/images/dice-check-5.png" width="120" alt="Dice rolls showing 5 pips">](docs/images/dice-check-5.png)
[<img src="docs/images/dice-check-6.png" width="120" alt="Dice rolls showing 6 pips">](docs/images/dice-check-6.png)



The project combines computer vision, robot motion planning, calibration, and
custom gripper hardware. Python handles perception and game control; C++ handles
motion planning and execution through ROS 2 and MoveIt 2.

## Overview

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


## Locating the pieces

Pieces are located using basic Computer Vision, no machine learning or deep learning.

![First saved board image with all piece calibration overlays enabled: contours, mirror axes, bounding boxes, base edges, height midpoints, dimensions, and detected and tracked base centers](docs/images/piece-calibration.png)

1. Getting those results, first the pieces are extracted using HSV and/or LAB colors, here are the contours resulting from those:

![Close-up of the four yellow pieces with only their detected contours overlaid](docs/images/yellow-piece-contours.png)

2. A C++ tool estimates symmetry lines from the contours:

![Close-up of the four yellow pieces with only their mirror axes overlaid](docs/images/yellow-piece-mirror-axes.png)

3. And from those we estimate the points where the pieces meet the board, providing the position used for pickup:

![Close-up of the four yellow pieces with only their estimated base centers overlaid](docs/images/yellow-piece-base-centers.png)

4. Handling special cases

Finding the pieces has been somewhat stable, but due to shadows sometimes having very similar colors 
like some parts of the pieces themselves, there have been issues.  
Especially in situations where pieces are closer together, the contours wrongfully merge them. Some extra logic
checks if the areas are higher than a threshold, and then only checks which middles of fields the contour goes around:  

5. Finding base points relative to the robot

There are 4 ArUco around the board that have known positions relative to the robot, so their detected
image corners and the camera calibration let OpenCV's `solvePnP()` calculate the camera's position 
and orientation relative to the robot. Each detected base-center pixel is corrected for 
lens distortion and converted into a viewing ray in robot coordinates. Intersecting that 
ray with the board plane at its known height gives the piece's base position in metres 
relative to the robot.

![Top view of the Ludo board](docs/images/board_top.png)

#### Handling different lighting situations throughout the day
There's a lot of parameters involved for all the steps shown above.

![Piece calibration controls for HSV and LAB color ranges, mask groups, and mask visibility](docs/images/piece-calibration-parameters.png)

To find the best values that work with most lighting situations, the game can store images at it plays throughout the day.
In board_calibrate.py there's a slider that can slide through those images, so when you make some changes to fix 
the detections in certain image, you can immediately check the other situations if it's still holding up.


## Classifying the dice
Finding the dice has a similar Aruco and projection setup, but everything before that is much simpler:  
We just find a yellow blob first (light blue contours) using HSV colors, and in there use Hough Circles (red) to count the dots:  
![Dice classification detecting four pips, with the die outline and pip circles overlaid](docs/images/dice-classification.png)  
The actual position of the dice (blue dot) is estimated by just getting the middle of all the detected dots.  

While the detection is relatively simple, it has been challenging to read the dice quickly but reliable, so the
order has been quite crucial:  
First the yellow blob is detected, and needs to stay unchanged for 150 ms, then the dots are detected and those need to stay unchanged for 200 ms.
Only then the count is confirmed, and the robot can start its move.


## Kinematics

While in most of the code we deal with position of the grasp point of the gripper, the information we pass to ros2 MoveIt is just 
joint angles.  
[image of the grasp point]
The C++ inverse-kinematics code calculates the robot’s joint angles from the desired grasp position and gripper tilt, 
using trigonometry such as the law of cosines.  
Gripper tilt is the angle of how much we want the gripper to be rotated. A value of 0 would make it just rotate downwards.
Ideally we would always want to just rotate it downwards, however the robot arm is not long enough to reach the furthest away
pieces by having the gripper rotated downwards.  
To pickup pieces that are closer to the robot, it cannot be rotated too much otherwise the arm could collide with itself.  
The next problem is that when he picks up a piece, the tilt has to be as similar as possible to where he places the same piece. 
If those tilt values are too different, the placing would get so unstable to a point that a piece might fall over right away.  
So there's some logic in the Python code that finds the best tilt value with the least amount of error.


## Ros2 - MoveIt
In planning, we use MoveIt Task Constructor to build different stages - for example approach, set gripper opening,
pickup, lift, transfer, release and go back to home.
Each stage has different settings of how fast it should happen, how precise it should be (being too precise can result in too long waiting times),
some extra collisions and some constraints.

The Python code is calling Ros services created in C++ that are moving the pieces and rolling the dice.  
There's 2 services for each task - planning and executing. This is because planning one move can take 
up to a few seconds, so while moving pieces, we already plan the dice rolling. And while we roll the dice,
we already plan the piece moves for each possible dice number. So once the rolling is finished and the pips are
counted, we pick the matching piece plan and execute it.  


### Avoiding Piece Obstacles

To avoid crashing into other pieces, all the piece where passed to Ros as cylinders:  
[picture of the cylinders]

The radii of those cylinders are getting changed per stage. For example on pick up where the motion is slower,
the radius of the cylinders can be smaller, because small intersections would most likely not cause big issues.  
On faster motions such as moving from pickup location to destination location, the robot usually deviates slightly
from the exact assigned path. Therefore the collision cylinders need to be thicker to avoid pieces even coming too close
together. During planning we also try a few different radii settings using Fallbacks containers. This is because ideally
we want to have thick collision cylinders to avoid collisions at all cost - but we also don't want the game to halt just
because some tiny and harmless collisions are detected.

The real robot deviating from its assigned path on fast motions has been a big troubling factor. If instead of a $1.5k robot
I had bought a $20k robot, this would have been easier - but on this project at first in around 1 of every 100 moves the 
robot on bigger moves got dragged down by gravity into the floor, which made him loose the piece he was holding. To avoid
that, a transfer collision floor was created, that is lifted slightly above the ground.  
Also once every while, MoveIt created some moves that might be efficient from a calculation point, but made the robot 
move far away and come back, resulting in some risky situations.  Some position constraints where implemented to make 
the grasp position not go unnecessary far away. 


### Handling the Dice Bowl Collisions
In the dice_calibration.py tool we draw the bowl using just 4 points. He knows how high the bowl is, and from that he 
creates the required geometry for the collisions.  
[picture of rviz bowl]
As you can see in this rviz screenshot, the computer model is not curved in at the base like it is in real. This is so
that not knowing about those curvings, the gripper correctly "bend" into the that part and this way he's able to pick up
the dice when it's at the edge. More detail further below - Finding the right Dice Bowl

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

![Board calibration joint offsets map with calibration points, connecting triangles, and joint-angle offsets](docs/images/joint-offsets-map.png)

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

[picture of gripper]

The default OpenMANIPULATOR-X robot has a few issues for this setup:

- The fingers are too wide: picking up or placing a piece can cause collisions with surrounding pieces.
- The arm cannot reach pieces that are too far away.
- The gripper cannot pick up the die when it is near the edge of the bowl.

So I needed to design an extra part that addresses these issues and can handle both pieces and dice.

- It needed to be longer to reach pieces farther away.
- It needed to be narrow enough to handle pieces in crowded areas, but wide enough to grip the die.
- It needed to be somewhat flexible to pick up the die near the bowl's edge, while still being strong enough to hold it.

This is the model I ended up with:

![Rendering of the custom gripper pad's stepped profile and recessed mounting hole](docs/images/gripper-pad.png)

I used AI to create the custom gripper pads because I had no CAD experience at
the time. Then I sent the STL file to a print shop, asking for TPU because it had
the right amount of flexibility.

The next issue was that the pads were too slippery. The die slipped out in almost
50% of pickup attempts. To solve that, I cut pieces from a rubber glove and stuck
them onto the gripper pads using a double-sided tape.

This worked surprisingly well - since then, I haven't observed a single case where
the die slipped from the gripper after pickup.


## Finding the right Dice Bowl
For pickup, ideally we'd just roll the dice on the flat ground. But obviously that has the issue that the dice would
roll away in a lot of cases.
So I needed a bowl that is high enough so that the dice doesn't bounce outside. But it has to be low enough so that it's
not in the way of the robot when he needs to pick up the dice when it's located close or even at the edge.   
With the right curviness of the bowl, and the right bendiness of the gripper, he was able to pick up the dice even when
it's located at the edge.
More detail on that is further above - ### Handling the Dice Bowl Collisions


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

The supported development platform is **Ubuntu 24.04, x86_64, Python 3.12,
and ROS 2 Jazzy**. Start with the
[official ROS 2 Jazzy Debian installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
including the ROS apt repository. The setup script installs project dependencies;
it does not configure a new Ubuntu or ROS installation.

### First setup

From the repository root:

```bash
./setup.sh --install-system
```

This command:

1. Sources ROS 2 Jazzy and installs the Ubuntu build tools, Python headers/venv,
   OpenCV development libraries, FFmpeg, colcon, and the listed ROS packages.
   This phase uses `sudo apt-get` and `rosdep`.
2. Checks the required [robot-definition correction](#robot-definition-17-mm-base-offset).
   If it is missing, apply the fix below and rerun `./setup.sh`.
3. Creates `game/.venv` if needed and installs the exact versions in
   [`game/requirements.txt`](game/requirements.txt).
4. Configures and builds the mandatory C++/pybind11 piece-detection helper with
   that venv's interpreter.
5. Builds the `ludo_player` ROS package with colcon and sources the result.
6. Checks the pip dependencies, imports the ROS messages and vision libraries,
   verifies ArUco support, and calls the native geometry helper with NumPy data.

The script does not launch cameras, upload Arduino firmware, move the robot, or
replace camera credentials, board/bowl calibration, or detector settings.

If system dependencies are already installed, omit the system installation:

```bash
./setup.sh
```

Check an existing installation without downloading, installing, or building:

```bash
./setup.sh --check
```

Both builds default to two compiler jobs. Use `./setup.sh --jobs 4` to change this.
The script resolves paths from its own location, so it can also be called from
another directory.

### Robot definition: 17 mm base offset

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

After the first successful build, this project's `install/setup.bash` includes
its recorded dependency prefixes. For a repeat check on such an installation:

```bash
source install/setup.bash
./setup.sh --check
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
