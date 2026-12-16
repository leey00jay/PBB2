import math

import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation
from pbb_perception.turn_velocity import TurningVehicles


def scene(t, rate=.2, ego_rate=.16):
    # 뒷면 중심이 속력 6m/s의 원호를 그린다. 자차는 다른 각속도로 돈다.
    base = math.pi - .08
    yaw = base + ego_rate*t
    pose = [*(rotation(base) @ [5*t, 0.]), 0., math.remainder(yaw, 2*math.pi)]
    a = rate*t
    delta = [6*math.sin(a)/rate, 6*(1-math.cos(a))/rate] if rate else [6*t, 0.]
    rear = rotation(base) @ (np.array([10., 3.]) + delta)
    angle = (rate-ego_rate)*t
    # 먼 쪽 끝이 보였다 가려져도 뒷면 위치는 같다.
    length = 4.4 if round(t*20) % 3 else 2.8
    center = rotation(yaw).T @ (rear-pose[:2]) + rotation(angle) @ [length/2, 0.]
    obj = dict(track_id=5, classification='VEHICLE', confidence=1.,
               size_m=[length, 1.8, 1.5], yaw=angle % math.pi, center=[*center, .8],
               velocity_valid=True, velocity_mps=[6., 0., 0.])
    expected = rotation(angle) @ [6., 2.2*rate]
    return pose, obj, expected


@pytest.mark.parametrize('sign', [1, -1])
def test_changing_length_and_ego_yaw(sign):
    correction = TurningVehicles()
    for i in range(21):
        if i in (4, 11):
            continue
        t = .05*i
        pose, obj, expected = scene(t, .2*sign, .16*sign)
        out = [obj]
        correction.correct(out, t, pose)
        assert obj['velocity_mps'] == [6., 0., 0.]
        if i < 13:
            assert out[0] is obj
        if i == 20:
            np.testing.assert_allclose(out[0]['velocity_mps'][:2], expected, atol=.015)
            assert dict(out[0], velocity_mps=obj['velocity_mps']) == obj


@pytest.mark.parametrize('rate,ego_rate', [(0., .2), (-.2, .2), (.2, 0.)])
def test_no_shared_turn(rate, ego_rate):
    correction = TurningVehicles()
    for i in range(21):
        t = .05*i
        pose, obj, _ = scene(t, rate, ego_rate)
        out = [obj]
        correction.correct(out, t, pose)
        assert out[0] is obj


@pytest.mark.parametrize('change', [
    dict(classification='PEDESTRIAN'), dict(velocity_valid=False),
    dict(velocity_mps=[-8., 0., 0.]), dict(confidence=.3),
    dict(center=[26., 4., .8]), dict(center=[10., -4., .8]), dict(track_id=7),
])
def test_reject_unreliable_or_unrelated_observation(change):
    correction = TurningVehicles()
    for i in range(21):
        t = .05*i
        pose, obj, _ = scene(t)
        if i == 20:
            obj.update(change)
        out = [obj]
        correction.correct(out, t, pose)
    assert out[0] is obj
    pose, obj, _ = scene(1.3)
    out = [obj]
    correction.correct(out, 1.3, pose)
    assert out[0] is obj


def test_tracker_keeps_original_velocity_for_association():
    tracker = Tracker()
    x, y, z = np.mgrid[-.5:.51:.05, -.5:.51:.1, .3:1.8:.3]
    for i in range(21):
        t = .05*i
        pose, obj, expected = scene(t)
        xy = np.column_stack((x.ravel()*obj['size_m'][0], y.ravel()*1.8))
        xy = xy @ rotation(obj['yaw']).T + obj['center'][:2]
        cloud = np.column_stack((xy, z.ravel())).astype(np.float32)
        observed, = tracker.detect(cloud, t, pose)
    old, _ = tracker.previous[observed['track_id']]
    assert observed is not old
    assert observed['velocity_valid']
    np.testing.assert_allclose(observed['velocity_mps'][:2], expected, atol=.02)
    assert dict(observed, velocity_mps=old['velocity_mps']) == old
