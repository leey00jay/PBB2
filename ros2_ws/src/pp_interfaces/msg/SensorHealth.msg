uint8 UNKNOWN=0
uint8 OK=1
uint8 STALE=2
uint8 FAILED=3
string sensor_name
uint8 status
# Last observed sample's simulation timestamp, not a renewed heartbeat time.
builtin_interfaces/Time last_sample_stamp
string detail
