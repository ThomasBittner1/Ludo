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

For a total replacement thickness t measured from the rigid mounting seat,
the left inner contact face is Y=0.0031-t metres, with a mirrored right face.
Given the stock finger-joint offsets and opening q, the nominal jaw gap is:
  gap = 2 * (0.021 + q + 0.0031 - t) metres

Ludo player uses a fixed 15 mm thick pad plus the 3.1 mm stock thin pad,
without tape. The thin pad projects 10 mm beyond the thick pad's front.
The shared geometry and gripper targets are defined in ../gripper.xacro.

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
