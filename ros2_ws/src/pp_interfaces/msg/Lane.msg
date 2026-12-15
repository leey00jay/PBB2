# Observation time and the coordinate frame used by centerline.
std_msgs/Header header
# Empty or invalid geometry must not be interpreted as a clear road.
bool valid
float32 confidence
geometry_msgs/Point[] centerline
float32 width_m
# camera, map, fused, or mock; never relabel map output as camera output.
string source
