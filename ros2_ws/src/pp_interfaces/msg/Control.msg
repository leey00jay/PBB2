# Command creation time. Actuation convention is CARLA VehicleControl.
std_msgs/Header header
uint64 command_id
uint64 source_plan_id
bool valid
# Zero duration is expired, not unlimited. Measured from header.stamp.
builtin_interfaces/Duration valid_for
# Normalized CARLA inputs: throttle/brake [0,1], steer [-1,1].
# steer is not an angle in radians; conversion belongs in the controller/adapter.
float32 throttle
float32 brake
float32 steer
bool hand_brake
bool reverse
bool hazard_lights
bool emergency_stop
string reason
