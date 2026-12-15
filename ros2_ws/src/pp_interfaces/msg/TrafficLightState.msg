# Input-image observation time. For simulator input, the simulation sample time.
std_msgs/Header header
uint8 UNKNOWN=0
uint8 RED=1
uint8 YELLOW=2
uint8 GREEN=3
uint8 state
bool valid
bool relevant_to_ego
float32 confidence
# A tracked signal identifier; not necessarily a CARLA actor identifier.
string signal_id
# camera, simulator, or mock. Choose one producer for the active mode.
string source
