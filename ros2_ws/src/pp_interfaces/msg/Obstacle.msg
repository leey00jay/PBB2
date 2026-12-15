# Frame and observation time are inherited from ObstacleArray.header.
uint32 track_id
uint8 UNKNOWN=0
uint8 VEHICLE=1
uint8 PEDESTRIAN=2
uint8 CYCLIST=3
uint8 STATIC=4
uint8 classification
geometry_msgs/Pose pose
# Bounding-box length, width and height in the obstacle's pose axes, in meters.
geometry_msgs/Vector3 size_m
# Ground-relative velocity, ego-motion compensated, expressed in array frame.
geometry_msgs/Vector3 velocity_mps
bool velocity_valid
float32 confidence
