# 오염 효과, 상자 간격, S3 배치 조건 시험 (서버 없이)
import json
import math
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from pbb_world.contamination import Contamination
from pbb_world.director import Director, oncoming_ready
from pbb_world.evaluate import box_corners, box_gap
from pbb_world.route_geometry import RouteTracker, load_route

ROOT = Path(__file__).resolve().parents[4]
SCENARIO = json.loads((ROOT / 'config/scenario.json').read_text())


def test_contamination_grows_and_stays():
    c = Contamination(320, 180, grow_s=2.5)
    img = np.full((180, 320, 3), 200, np.uint8)
    assert (c.apply(img, 0.0) == img).all()          # 시작 전 그대로
    c.begin(10.0)
    early = c.covered_fraction(c.progress(10.5))
    full = c.covered_fraction(c.progress(12.5))
    assert 0.0 < early < full
    assert full > 0.6
    late = c.apply(img, 30.0)
    assert late.mean() < img.mean() * 0.5             # 계속 유지


def test_box_gap():
    a = box_corners(0, 0, 0, 4, 2)
    b = box_corners(0, 3.5, 0, 4, 2)                    # 옆으로 1.5m 떨어짐
    assert math.isclose(box_gap(a, b), 1.5, abs_tol=1e-6)
    c = box_corners(1, 0.5, 0.3, 4, 2)
    assert box_gap(a, c) == 0.0


def test_s3_no_parked_cars_and_speed_gate():
    c = SCENARIO['S3_oncoming']
    assert not any('parked' in key or 'blocked' in key for key in c)
    d = Director.__new__(Director)
    d.selected_zone, d.actors = 'S3', []
    d._log = lambda event, count: None
    d._place_static()
    assert not d.actors
    assert not oncoming_ready(c, 289.99, 50/3.6)
    assert not oncoming_ready(c, 290, 44.99/3.6)
    assert oncoming_ready(c, 290, 45/3.6)
    assert oncoming_ready(c, 295, 50/3.6)
    assert oncoming_ready(c, c['latest_trigger_ego_s'], 30/3.6)


@pytest.mark.parametrize('kmh', [30, 35, 40])
def test_s3_starts_in_reverse_at_drawn_speed(kmh):
    import carla
    d = Director.__new__(Director)
    d.s3 = dict(SCENARIO['S3_oncoming'], oncoming_speed_kmh=kmh)
    d.actors, d.roles, d.onc_state, d.onc = [], {}, 'wait', None
    d.world, d.carla, d._log = Mock(), carla, Mock()
    d.b = Mock(route=load_route(ROOT / 'config/route.json'))
    d.tr = RouteTracker(d.b.route['points'])
    snap = Mock()
    snap.find.return_value = None
    d._oncoming(1., snap, 290., 44/3.6)
    d.world.try_spawn_actor.assert_not_called()
    d._oncoming(1.05, snap, 291., 45/3.6)
    d._oncoming(1.1, snap, 292., 46/3.6)
    d.world.try_spawn_actor.assert_called_once()
    tf = d.world.try_spawn_actor.call_args.args[1]
    x, y, yaw, _ = d.tr.point_at(d.s3['oncoming_spawn_s'])
    assert (tf.location.x, tf.location.y) == pytest.approx((x, -y))
    v = d.onc.set_target_velocity.call_args.args[0]
    assert (v.x, v.y) == pytest.approx((-math.cos(yaw)*kmh/3.6, math.sin(yaw)*kmh/3.6))
    assert v.x*tf.get_forward_vector().x + v.y*tf.get_forward_vector().y == pytest.approx(kmh/3.6)


@pytest.mark.parametrize('kmh', [30, 35, 40])
@pytest.mark.parametrize('ego', [45, 50])
def test_s3_meets_before_junction(ego, kmh):
    c = SCENARIO['S3_oncoming']
    line = json.loads((ROOT / 'config/traffic_lights.json').read_text())['lights'][1]
    for start in (c['trigger_ego_s'], c['latest_trigger_ego_s'] + ego/3.6*.05):
        gap = c['oncoming_spawn_s'] - start
        assert gap >= c['trigger_gap_m'] > 69
        detect = start + (gap - 69)*ego/(ego + kmh)
        meet = start + gap*ego/(ego + kmh)
        assert 290 <= detect < meet < line['junction_entry_s'] - 10


@pytest.mark.parametrize('lag,failed_kmh,decel', [(1.15, 44.4, 1.5), (1.5, 50, 2.5)])
def test_s4_room_to_slow_shift_and_stop(lag, failed_kmh, decel):
    import carla
    from pbb_world.route_build import load_map

    c = SCENARIO['S4_contamination']
    a, b = c['shoulder_space_s']
    road_map = load_map()
    tracker = RouteTracker(load_route(ROOT / 'config/route.json')['points'])
    # 인식 전까지 50km/h 등속으로 거리 상한을 잡고, 감속 뒤 14m 횡이동과 5m 정렬을 둔다.
    failed = c['trigger_ego_s'] + 50/3.6*lag
    slow = 15/3.6
    entry = failed + ((failed_kmh/3.6)**2 - slow**2)/(2*decel)
    goal = entry + 14 + 5
    assert a < failed < entry < goal <= b - 2.6
    assert lag + (failed_kmh/3.6 - slow)/decel + 14/slow + 10/slow < 30
    for i in range(2*a, 2*b+1):
        x, y, yaw, _ = tracker.point_at(i/2)
        w = road_map.get_waypoint(carla.Location(x=x, y=-y))
        assert not w.is_junction and w.road_id in (4, 8, 1)
        inner = w.get_right_lane()
        outer = inner.get_right_lane()
        assert inner.lane_type == outer.lane_type == carla.LaneType.Shoulder
        assert outer.right_lane_marking.type == carla.LaneMarkingType.Curb
        assert inner.lane_width + outer.lane_width >= 2.62
        # 목표 횡위치 -3m에서 폭 2.16m의 차체와 원점 모두 갓길에 든다.
        assert w.lane_width/2 + 1.08 < 3 < w.lane_width/2 + inner.lane_width + outer.lane_width - 1.08
        p = carla.Location(x=x+3*math.sin(yaw), y=-y+3*math.cos(yaw))
        assert road_map.get_waypoint(p, False, carla.LaneType.Any).lane_type == carla.LaneType.Shoulder


def test_50kmh_first_signal_and_pedestrian_margin():
    import carla
    v = 50/3.6
    light = SCENARIO['first_red_light']
    gap = light['stop_line_s'] - light['trigger_s']
    assert gap - v*(.35+.05) >= 50
    assert gap - 3.2 > .25*v + v*v/5
    c = SCENARIO['S5_pedestrian']
    stop = v*c['reaction_s'] + v*v/(2*c['assumed_decel_mps2'])
    release = stop + c['trigger_margin_m'] + v*1.3/c['pedestrian_speed_mps']
    # v50 실측 차로 진입 지연 0.85초와 발동 한 틱을 빼도 제동 여유가 남는다.
    assert release - v*(.85+.05) > stop
    d = Director.__new__(Director)
    d.s5, d.carla, d.walker, d.walker_state = c, carla, Mock(), 'ready'
    d.walk_dir, d._log = carla.Vector3D(y=1.), Mock()
    snap = Mock()
    snap.find.return_value = None
    start = c['pedestrian_s'] - 2.4 - release
    d._pedestrian(1., snap, start - .01, v, None)
    d.walker.apply_control.assert_not_called()
    d._pedestrian(1.05, snap, start + .01, v, None)
    d.walker.apply_control.assert_called_once()
    assert d.walker_state == 'walking'


@pytest.mark.parametrize('width,height,seed', [(321, 181, 13), (960, 540, 7)])
def test_sparse_contamination_matches_original_mask(width, height, seed):
    import cv2
    c = Contamination(width, height, seed=seed)
    rng = np.random.default_rng(seed)
    blobs = [(rng.uniform(.15, .85)*width, rng.uniform(.2, .85)*height,
              rng.uniform(.18, .32)*width, rng.uniform(0., .6)) for _ in range(9)]
    noise = rng.random((height//8+1, width//8+1)).astype(np.float32)
    noise = cv2.resize(cv2.GaussianBlur(noise, (5, 5), 0), (width, height))
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    # 최적화 전 전체 화면 식을 독립적으로 계산한다. 구간 경계 양쪽과 실제 10Hz 시점도 검사한다.
    samples = set(np.linspace(0., 1., 26))
    for p in [i/8 for i in range(9)] + [delay*.5 for _, _, _, delay in blobs]:
        samples.update([p, math.nextafter(p, 0.), math.nextafter(p, 1.)])
    for p in samples:
        expected = np.zeros((height, width), np.float32)
        for cx, cy, radius, delay in blobs:
            q = (p - delay*.5)/(1 - delay*.5)
            if q <= 0:
                continue
            rr = radius * math.sqrt(min(1., q))
            d = np.sqrt((xx-cx)**2 + (yy-cy)**2) / max(1., rr)
            d -= (noise-.5)*.6
            expected = np.maximum(expected, np.clip((1.15-d)*4., 0., 1.))
        np.testing.assert_array_equal(c.mask(p), expected)
