#!/usr/bin/env bash
# 사용법: tools/carla_lock.sh <이름> <명령...>
# CARLA는 그래픽카드 때문에 한 번에 하나만 켠다. 누가 쓰는 중이면 끝날 때까지 기다린다.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"; shift
mkdir -p "$ROOT/runs"
exec 9>"$ROOT/runs/.carla.lock"
if ! flock -n 9; then
    echo "CARLA 사용 중: $(cat "$ROOT/runs/.carla_owner" 2>/dev/null) / 기다리는 중..."
    flock 9
fi
echo "$NAME $(date '+%F %T') pid=$$" > "$ROOT/runs/.carla_owner"
"$@"
status=$?
: > "$ROOT/runs/.carla_owner"
exit $status
