# Common estimation time/frame for all obstacles in this array.
std_msgs/Header header
# valid + empty: detector ran, no detection. invalid: result is unavailable.
# Neither state proves that unobserved space is free.
bool valid
string source
pp_interfaces/Obstacle[] obstacles
