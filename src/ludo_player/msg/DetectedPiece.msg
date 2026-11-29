# Measured contact point on the board in the world frame, in metres.
geometry_msgs/PointStamped base
string color
# Additive calibration offsets for joint1 through joint4, in radians.
float64[4] joint_offsets
# Nominal pickup tilt from vertically down, in radians.
float64 gripper_tilt_radians
# Grasp-frame height above the measured base, in metres.
float64 grasp_height
