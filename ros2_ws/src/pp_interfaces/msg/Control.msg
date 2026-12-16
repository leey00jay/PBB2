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
# 0.3.0: turn signal for the vehicle lights (TURN_* as in Planning); hazard_lights takes priority.
int8 TURN_NONE=0
int8 TURN_LEFT=1
int8 TURN_RIGHT=2
int8 turn_signal
bool emergency_stop
string reason
# 0.2.0: sound the horn this cycle (the CARLA adapter plays a sound; CARLA has no horn API).
bool horn
