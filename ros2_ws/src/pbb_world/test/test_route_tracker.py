# 경로 진행 거리 계산 시험
import json
from pathlib import Path

from pbb_world.route_geometry import RouteTracker

ROOT = Path(__file__).resolve().parents[4]


def test_progress_and_sign():
    pts = json.loads((ROOT / 'config/route.json').read_text())['points']
    tr = RouteTracker(pts)
    x, y, yaw, _ = tr.point_at(10.0)
    s, cte = tr.locate(x, y)
    assert abs(s - 10.0) < 0.2 and abs(cte) < 0.05
    import math
    # 왼쪽으로 1m 옮기면 + 오차
    s, cte = tr.locate(x - math.sin(yaw), y + math.cos(yaw))
    assert abs(cte - 1.0) < 0.1


def test_end_not_confused_with_start():
    pts = json.loads((ROOT / 'config/route.json').read_text())['points']
    tr = RouteTracker(pts)
    # 출발 직후에는 끝점(10m 뒤) 대신 앞쪽을 찾는다
    x, y, _, _ = tr.point_at(0.5)
    s, _ = tr.locate(x, y)
    assert s < 5
