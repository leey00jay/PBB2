#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PP_ROOT"
if [[ ! -f ros2_ws/install/pp_control/share/pp_control/package.bash || ! -x .venv/bin/python ]]; then
    bash "$PP_ROOT/setup_control.sh"
fi
source /opt/ros/humble/setup.bash
source "$PP_ROOT/ros2_ws/install/setup.bash"
exec "$PP_ROOT/.venv/bin/python" -m pp_control.run_demo --project-dir "$PP_ROOT" "$@"
