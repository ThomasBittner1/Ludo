# Horizontal distance from the shoulder axis and absolute world Z, in metres.
float64 distance
float64 height
# Separate nominal tilt intervals in radians; no calibration or world-obstacle checks.
# Startup tables check self-collisions within 75 mm for open and closed piece grips.
float64[] min_tilts_radians
float64[] max_tilts_radians
