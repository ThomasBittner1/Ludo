geometry_msgs/Point pickup_position
geometry_msgs/Point lifted_position
float64 pickup_tilt_radians
float64 lifted_tilt_radians
float64[4] joint_offsets
bool move_to_pickup_only
geometry_msgs/Point destination_position
geometry_msgs/Point lifted_destination_position
float64 destination_tilt_radians
float64 lifted_destination_tilt_radians
float64[4] destination_joint_offsets
ludo_player/DetectedPiece[] pieces
# Select each pose's tilt using exact-position IK and its joint offsets.
# False preserves explicitly requested calibration angles.
bool automatic_tilts
