Stock palm meshes without pads for Ludo player
=============================================

Provenance
----------
Derived from ROBOTIS open_manipulator_description version 4.1.3, installed at:
  /opt/ros/jazzy/share/open_manipulator_description/meshes/open_manipulator_x/
  gripper_left_palm.stl
  gripper_right_palm.stl

Vendor repository: https://github.com/ROBOTIS-GIT/open_manipulator
The installed vendor package declares the Apache 2.0 license. Retain the vendor's
attribution and applicable license when redistributing these derived assets.
The license is included here as LICENSE-ROBOTIS.txt. Vendor package authors
include Hye-Jong KIM, Sungho Woo, Wonho Yun and Woojin Wie.

The vendor meshes already contain a thin rubber pad. Each source binary STL has
two disconnected components: the rigid palm and its thin rubber pad. These files
remove only the latter component so that a replacement pad can be represented
once, rather than adding the replacement over the old modeled pad.

No retained vertices, normals, or triangle records were reshaped, translated,
rescaled, rounded, repaired, or regenerated. Only the STL triangle count and list
change. Original installed files are not modified. Coordinates remain in mm;
the URDF must use mesh scale="0.001 0.001 0.001".

Geometry of the removed thin pads
--------------------------------
Bounding boxes in the associated gripper_<side>_link frame, mm:
  left:  X 26.2 .. 63.2, Y  0.0 .. 3.1, Z -7.5 .. 7.5
  right: X 26.2 .. 63.2, Y -3.1 .. 0.0, Z -7.5 .. 7.5

The removed pads thus have a 37 x 15 mm bounding footprint and 3.1 mm thickness.
Their planar mounting seats are at left Y=+3.1 mm and right Y=-3.1 mm. These are
dimensions of the thin pad in the installed CAD mesh, not verified dimensions
of the user's replacement thicker pads. The new pad thickness and footprint
must match the physical pads; a bounding box does not reproduce corner rounding.

For a total replacement thickness t, the calibrated placement below puts the
left inner contact face at Y=-t metres, with a mirrored right face.
Given the stock finger-joint offsets and opening q, the modeled jaw gap is:
  gap = 2 * (0.021 + q - t) metres

Current printed pad
-------------------
gripper_pad.stl is the approved CAD pad from cad/gripper_pad/pad.stl. Its mesh
coordinates are in mm, with X forward, Y across its 15 mm width, and Z inward
from the bare mounting face. It contains a 37 x 15 x 12 mm mounting section and
a 55 x 15 x 4 mm forward lip at heights 8..12 mm, for 92 mm total length.
The 3 mm screw bore and 7 mm nut/washer recess (9.5 mm deep) are present in the visual mesh.

The robot places the rear edge at finger X=26.2 mm and Y=0 mm in each finger
frame. This shifts each pad 3.1 mm toward the other from the stock mounting
seats, reducing the total jaw gap by 6.2 mm to match the physical mounting.
Each fixed pad joint rotates the CAD frame by +/-90 degrees around X.
Both pads share this mesh, with scale="0.001 0.001 0.001".
Collision geometry uses the two stepped boxes and conservatively fills the
small screw voids. Mass, centre of mass and inertia are exported from the CAD
solid using nominal TPU density 1200 kg/m^3.

To regenerate the CAD and update the robot from the same dimensions, run:
  PYTHONPATH="$HOME/Applications/FreeCAD-1.1.4/usr/lib" "$HOME/Applications/FreeCAD-1.1.4/AppRun" python cad/gripper_pad/build_pad.py --export-robot
This updates this mesh and ../gripper_pad_dimensions.xacro together.
The shared placement and grasp frame are defined in ../gripper.xacro.
Gripper poses are independent total gaps between the inner pad faces, in mm,
defined in ../../src/robot_services.cpp: open_piece=20, open_dice=30,
close_piece=8, close_dice=10, release_piece=14. The same file defines the
linear calibration: joint_position = (gap_mm - GRIPPER_ZERO_GAP_MM) *
GRIPPER_JOINT_METRES_PER_GAP_MM, with defaults 23 mm and 0.0005 m/mm.
Rebuild the node and restart the robot launch after changing these values.
The printing-orientation STL is a
rotated shop export and must not replace this robot-frame mesh.

Retained rigid-palm bounding boxes, mm:
  left:  X -23.1 .. 65.0, Y -12.15 .. 27.6, Z -29.0 .. 29.0
  right: X -23.1 .. 65.0, Y -27.6 .. 12.15, Z -29.0 .. 29.0

SHA-256 (vendor version used for this extraction)
------------------------------------------------
source left:
  fb4dfabe68712bbba34deb9f8469f9187009c07579dccd5401b82d08de425267
source right:
  a5bfc10a067c806a19062e2fcb58989623a09edc0e9bbc4fd735a56d83f99752
no_pads left:
  650fc2c485142da525cfa126266d7955dc023cfdd23b85af7309e74fdfbab5f7
no_pads right:
  af50ef381af4dd8ca75073689228d1af3ee20a5ee4a24acac1577c606196dcef
