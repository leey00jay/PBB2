import csv
import json
import math
from pathlib import Path

import pytest

from pbb_planning.hdmap import load_route, fixed_signals
from pbb_planning.planner import Mode, Planner, Pose
from pbb_planning.route import Route

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def town():
    xodr = json.loads((ROOT / 'config/planning.json').read_text())['xodr']
    return load_route(ROOT / 'runs/planning/temporary', xodr)


def check_path(path, xy):
    assert math.dist(path[0][:2], xy) <= 1.
    assert all(0 < math.dist(a, b) <= 1.000000001 for a, b in zip(path, path[1:]))


def test_town(town):
    assert len(town.signals) >= 3
    # 연석까지 두 개의 연속 Shoulder. 오른쪽 주행 차로는 갓길에 포함하지 않는다.
    assert town.road(0).shoulder == pytest.approx(2.5+.635)
    assert town.road(0).width == 3.5 and town.road(0).right_lane == 3.5
    assert any(r.junction for r in town.roads)
    assert town.speed(0, 0, 30) == pytest.approx(30/3.6)
    assert town.speed(0, 0, 50) == pytest.approx(50/3.6)
    for i, s in enumerate(town.s):
        path = town.path(s, 12.)
        check_path(path, town.xy[i])
        assert path[-1] == town.point(s+48)
        assert town.speed(s, 12., 50)**2 * town.curvature[i] <= 2.0000001
    print('Town', town.length, len(town.s), max(town.curvature), len(town.signals))


def test_end_and_hint(town):
    planner = Planner(town, 30, map_only=True)
    x, y, _ = town.point(town.length)
    planner.on_pose(Pose(0., x, y, 0., 0.))
    plan = planner.step(0.)
    assert plan.mode == Mode.STOP and plan.speed == 0. and plan.stop == (x, y, 0.)
    r = Route([(0, 0, 0), (50, 0, 0), (50, 1, 0), (0, 1, 0)])
    assert r.project(10, .9, hint=9) == (10., -.9)


def test_files(tmp_path):
    xodr = json.loads((ROOT / 'config/planning.json').read_text())['xodr']
    pts = [dict(x=-83.+i, y=-24.45, z=0, yaw=0, road_id=18, lane_id=-1, s=i)
           for i in range(5)]
    (tmp_path/'route.json').write_text(json.dumps(dict(map='Town10HD', frame='map', points=pts)))
    light = dict(opendrive_id='11', road_id=18, lane_id=-1, stop_line=pts[3])
    (tmp_path/'traffic_lights.json').write_text(json.dumps({'lights': [light]}))
    route = load_route(tmp_path, xodr)
    assert route.signals[0].s == 3.
    assert fixed_signals(route, [dict(light, lane_id=-2)]) == []


@pytest.mark.parametrize('name', ['day', 'rain_night'])
def test_telemetry(town, name):
    planner = Planner(town, 30, map_only=True)
    errors, gaps, acc = [], [], []
    with (ROOT / f'data/capture_{name}/telemetry.csv').open() as f:
        for row in csv.DictReader(f):
            t = float(row['sim_time'])
            x, y = float(row['carla_x_m']), -float(row['carla_y_m'])
            yaw = math.atan2(*town.tangent[town.index(float(row['route_progress_m']))][::-1])
            planner.on_pose(Pose(t, x, y, yaw, float(row['speed_mps'])))
            plan = planner.step(t)
            check_path(plan.path, (x, y))
            assert plan.source == 'map'
            errors.append(abs(planner.s-float(row['route_progress_m'])))
            gaps.append(math.dist(plan.path[0][:2], (x, y)))
            acc.append(plan.speed**2*town.curvature[town.index(planner.s)])
    print(name, len(errors), 's_error', max(errors), 'start_gap', max(gaps), 'ay', max(acc))
    assert max(errors) < .1 and max(acc) <= 2.000001


@pytest.mark.parametrize('value', [0., -1., math.inf, math.nan])
def test_invalid_curve_acceleration(value):
    with pytest.raises(ValueError):
        Route([(0., 0., 0.), (1., 0., 0.)], curve_lateral_accel_mps2=value)


def test_curve_acceleration_setting_preserves_ice_and_deceleration(tmp_path):
    source = ROOT/'config'
    cfg = json.loads((source/'planning.json').read_text())
    assert cfg['curve_lateral_accel_mps2'] == 2.
    for name in ('route.json', 'traffic_lights.json'):
        (tmp_path/name).write_bytes((source/name).read_bytes())
    for accel in (2., 3.8):
        cfg['curve_lateral_accel_mps2'] = accel
        (tmp_path/'planning.json').write_text(json.dumps(cfg))
        road = load_route(tmp_path, cfg['xodr'])
        v = 50/3.6
        assert road.speed(15.5, v, 50.)*3.6 == pytest.approx(
            30.82 if accel == 2. else 42.48, abs=.02)
        assert road.speed(175., v, 50.) == road.speed(268., v, 50.) == 30/3.6
        assert road.speed(299., v, 50.) == road.speed(685., v, 50.) == v
        for i, ds in enumerate(road.ds):
            assert road.limit2[i] <= road.limit2[i+1] + 2*1.5*ds + 1e-7
            assert road.limit2[i]*road.curvature[i] <= accel + 1e-7
