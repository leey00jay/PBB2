# Plan creation time and the frame of path and stop_target.
std_msgs/Header header
uint64 plan_id
uint64 source_perception_id
bool valid
# Zero duration is expired, not unlimited. Measured from header.stamp.
builtin_interfaces/Duration valid_for
uint8 STOP=0
uint8 FOLLOW=1
uint8 CAUTIOUS=2
uint8 YIELD=3
uint8 AVOID=4
uint8 EMERGENCY_BRAKE=5
uint8 MINIMAL_RISK_STOP=6
uint8 mode
# All path frames must agree with header.frame_id.
nav_msgs/Path target_path
# Nonnegative target speed for the current control cycle, in m/s.
float32 target_speed_mps
bool stop_target_valid
geometry_msgs/Point stop_target
# Highest-priority stopping request; not a raw brake actuator value.
bool emergency_stop
string reason
# 0.2.0: signals the planner requests from the vehicle (applied via /control).
bool hazard_lights
bool horn
# 0.3.0: turn signal the planner requests when changing lanes; hazard_lights takes priority.
int8 TURN_NONE=0
int8 TURN_LEFT=1
int8 TURN_RIGHT=2
int8 turn_signal
# Which lane geometry the path came from: camera, map, fused, or none.
string path_source
