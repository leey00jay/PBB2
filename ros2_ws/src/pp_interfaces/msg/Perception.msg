# Assembly time, not a replacement for each component's observation time.
std_msgs/Header header
# Monotonic within a producer's run; timestamp also identifies a run/reset.
uint64 sequence_id
pp_interfaces/Lane lane
pp_interfaces/TrafficLightState traffic_light
pp_interfaces/ObstacleArray obstacles
# OccupancyGrid carries its own timestamp/frame. -1 means unknown space.
bool free_space_valid
string free_space_source
nav_msgs/OccupancyGrid free_space
pp_interfaces/SensorHealth[] sensors
