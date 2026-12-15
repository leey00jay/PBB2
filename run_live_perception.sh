#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PP_ROOT"
if [[ ! -x "$PP_ROOT/.venv/bin/python" ]]; then
    echo '프로젝트 Python 환경(.venv/bin/python)이 없습니다.' >&2
    exit 1
fi
export PYTHONPATH="$PP_ROOT/ros2_ws/src/pp_control${PYTHONPATH:+:$PYTHONPATH}"
exec "$PP_ROOT/.venv/bin/python" -m pp_control.live_perception --project-dir "$PP_ROOT" "$@"
