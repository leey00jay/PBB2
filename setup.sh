#!/usr/bin/env bash
# 처음 한 번 실행: 파이썬 환경(.venv)과 ROS 2 작업공간을 준비한다.
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source /opt/ros/humble/setup.bash
if [[ ! -x .venv/bin/python ]]; then
    /usr/bin/python3 -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import carla' >/dev/null 2>&1; then
    .venv/bin/python -m pip install --no-index --no-deps \
        /home/leey00jae/CARLA/PythonAPI/carla/dist/carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl
fi
cd "$ROOT/ros2_ws"
colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
"$ROOT/.venv/bin/python" -c 'import carla, rclpy, pp_interfaces.msg; print("준비 완료")'
