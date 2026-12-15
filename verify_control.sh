#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PP_ROOT"
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
mkdir -p runs/control_verification
export ROS_DOMAIN_ID=79
export ROS_LOCALHOST_ONLY=1
export ROS_LOG_DIR="$PP_ROOT/runs/control_verification/ros_logs"
exec "$PP_ROOT/.venv/bin/python" -m pytest -q ros2_ws/src/pp_control/test \
    --junitxml="$PP_ROOT/runs/control_verification/results.xml" "$@"
