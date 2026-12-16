string sample_id
string calibration_group
int32 field_index -1
# Nominal world position in metres.
geometry_msgs/Point position
# Motor minus nominal joint1 through joint4 angles, in radians.
float64[4] joint_offsets
