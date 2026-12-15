#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PP_ROOT"
if [[ ! -x "$PP_ROOT/.venv/bin/python" ]]; then
    echo 'CARLA용 Python 환경(.venv/bin/python)을 찾지 못했습니다.' >&2
    exit 1
fi
# Load directly from source: no ROS setup, colcon build, or driving nodes.
export PYTHONPATH="$PP_ROOT/ros2_ws/src/pp_control${PYTHONPATH:+:$PYTHONPATH}"
exec "$PP_ROOT/.venv/bin/python" -m pp_control.map_only --project-dir "$PP_ROOT" "$@"
