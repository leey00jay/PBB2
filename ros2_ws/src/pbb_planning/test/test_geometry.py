import csv
import json
import math
from pathlib import Path

import pytest

from pbb_planning.maneuver import shoulder_shift, stop_goal, approach_speed
from pbb_planning.observations import Pose, PoseHistory, lane_shift
from pbb_planning.route import Road
from samples import lane, straight

ROOT = Path(__file__).resolve().parents[4]


def test_history():
    h = PoseHistory()
    for i in range(61):
        h.add(Pose(.05*i, i, 0., math.radians(179 if i%2 else -179), i))
    assert abs(h.at(2.975).yaw) == pytest.approx(math.pi)
    assert h.at(1.5).x == 30 and h.at(3.01) is None and h.at(.9) is None


def test_older_camera_and_rejections():
    h = PoseHistory()
    h.add(Pose(1., 0., .2, 0., 10.))
    h.add(Pose(1.1, 1., .4, 0., 10.))
    h.add(Pose(1.2, 2., 1., 0., 10.))
    r = straight()
    assert lane_shift(lane(1.05), h, r, 2., 1.2) == pytest.approx(-.3*.8*.55)
    assert lane_shift(lane(1.05, 1.), h, r, 2., 1.2) == -.5
    for obs in (lane(1.05, 0., .1), lane(.85), lane(1.05, 2.), lane(1.05, math.nan)):
        assert lane_shift(obs, h, r, 2., 1.2) is None
    assert lane_shift(lane(1.), h, r, 2., 1.4) is None


def test_shift_stop_and_return():
    r = straight()
    shift = shoulder_shift(r, 5., 20., 30., back=32.)
    assert shift(5.) == 0 and shift(46.) == 0
    assert shift(12.5) == pytest.approx(shift(39.))
    assert shift(20.) == shift(31.) == pytest.approx(2.65)
    assert stop_goal(r, 28., shift) == (28., -2.65, 0.)
    assert stop_goal(r, 28.) == (28., 0., 0.)
    assert approach_speed(8., 3.2, 3.2) == 0.
    path = r.path(5., 12., shift)
    assert max(math.dist(a, b) for a, b in zip(path, path[1:])) <= 1.00000001
    assert shoulder_shift(straight(0.), 0., 15., 20.) is None
    r.roads[22] = Road(junction=True)
    assert shoulder_shift(r, 5., 20., 30.) is None


@pytest.mark.parametrize('name', ['day', 'rain_night'])
def test_exposure_times(name):
    directory = ROOT / f'data/capture_{name}'
    with (directory/'front_camera/frames.jsonl').open() as f:
        stamps = [json.loads(line)['timestamp'] for line in f]
    with (directory/'telemetry.csv').open() as f:
        rows = list(csv.DictReader(f))
    # 실제 위치와 영상 시각에 차선 점만 합성. 150ms 지연시킨 뒤 촬영 위치 복원.
    h = PoseHistory()
    j = 0
    errors = []
    for i, row in enumerate(rows):
        t = float(row['sim_time'])
        h.add(Pose(t, float(row['carla_x_m']), -float(row['carla_y_m']), 0.,
                   float(row['speed_mps'])))
        while j < len(stamps) and t-stamps[j] >= .149:
            pose = h.at(stamps[j])
            assert pose is not None
            errors.append(math.dist(pose.world(5., .2),
                                    (float(rows[i-3]['carla_x_m'])+5.,
                                     -float(rows[i-3]['carla_y_m'])+.2)))
            j += 1
    print(name, 'exposures', j, 'max_error', max(errors))
    assert j > 600 and max(errors) < 1e-5
