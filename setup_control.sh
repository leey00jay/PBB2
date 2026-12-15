#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PP_ROOT"
source /opt/ros/humble/setup.bash
if [[ ! -x .venv/bin/python ]]; then
    /usr/bin/python3 -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import carla' >/dev/null 2>&1; then
    .venv/bin/python -m pip install --no-index --no-deps \
        /home/leey00jae/CARLA/PythonAPI/carla/dist/carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl
fi
cd "$PP_ROOT/ros2_ws"
colcon build --packages-up-to pp_control --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
"$PP_ROOT/.venv/bin/python" -c 'import carla, rclpy, pp_control, pp_interfaces; print("Control environment ready")'
