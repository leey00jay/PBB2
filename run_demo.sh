#!/usr/bin/env bash
# 한계상황 시연 실행: bash run_demo.sh [--seed N] [--traffic off] [--zone S3] [--record-sensors] [--headless] [--no-hud] [--timeout 480] [--speed-kmh 30] ...
# 끝내기: Ctrl+C 또는 화면 창에서 Q
set -e
cd "$(dirname "$0")" || exit 1
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export PYTHONPATH="$PWD/ros2_ws/src/pbb_world:$PWD/ros2_ws/src/pbb_perception:$PWD/ros2_ws/src/pbb_planning:$PWD/ros2_ws/src/pbb_control:$PYTHONPATH"
export PYTHONNOUSERSITE=1
exec "$PWD/.venv/bin/python" -m pbb_world.launcher --project-dir "$PWD" "$@"
