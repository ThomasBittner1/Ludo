# Measured contact point on the board in the world frame, in metres.
geometry_msgs/PointStamped base
string color
int32 id
# Additive calibration offsets for joint1 through joint4, in radians.
float64[4] joint_offsets
# Nominal pickup bend from vertically down, in radians.
float64 bend
# Grasp-frame height above the measured base, in metres.
float64 grasp_height
