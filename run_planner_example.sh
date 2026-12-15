#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
source "$PP_ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_LOCALHOST_ONLY=1
export ROS_LOG_DIR="$PP_ROOT/runs/team_planner/ros_logs"
mkdir -p "$ROS_LOG_DIR"
exec /usr/bin/python3 -m pp_control.team_planner "$@"
