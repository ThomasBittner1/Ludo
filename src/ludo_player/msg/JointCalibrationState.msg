# Read-only metadata for the active C++ interpolation map.
string configuration_path
uint64 revision
# Nominal world positions in metres, in the C++ mesh's vertex order.
geometry_msgs/Point[] positions_m
# Consecutive pairs of indices into positions_m define mesh edges.
uint32[] edge_indices
