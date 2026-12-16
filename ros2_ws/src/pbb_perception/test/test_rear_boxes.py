import math

import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation
from pbb_perception.rear_boxes import RearBoxes


def observation(t, sign=1, *, jump=False, ego_rate=.18, lateral=0.):
    # 가속하는 차의 뒤판을 관측한다. 자차는 지도 yaw의 ±π 경계를 지난다.
    base = sign*(math.pi-.04)
    yaw = base + sign*ego_rate*t
    pose = [*(rotation(base) @ [6*t, 0.]), 0., math.remainder(yaw, math.tau)]
    heading = base + sign*.38
    rear = rotation(base) @ [11., sign*4.] + rotation(heading) @ [5*t+t*t, lateral]
    relative = rotation(yaw).T @ (rear-pose[:2])
    angle = heading-yaw
    center = relative + rotation(angle) @ [2.1, 0.]
    velocity = rotation(angle) @ [5+2*t, 0.]
    if jump:
        # 근거리에서 끝면 방향을 잘못 잡고 중심 추적 ID가 바뀐 경우.
        angle -= sign*.43
        relative += rotation(heading-yaw) @ [-.1, .3*sign]
    length = 3.2 if jump else 4.2
    measured = relative + rotation(angle) @ [length/2, 0.]
    obj = dict(classification='VEHICLE', center=[*measured, .8], yaw=angle % math.pi,
               size_m=[length, 1.5 if jump else 1.8, 1.25], confidence=1.,
               track_id=8 if jump else 3, velocity_valid=not jump,
               velocity_mps=[0., 0., 0.] if jump else [*velocity, 0.])
    return pose, obj, center, velocity


def history(sign=1, *, ego_rate=.18, valid=True, count=12):
    model = RearBoxes()
    for i in range(count):
        t = .05*i
        pose, obj, _, _ = observation(t, sign, ego_rate=ego_rate)
        obj['velocity_valid'] = valid
        model.correct([obj], t, pose)
    return model


@pytest.mark.parametrize('sign', [-1, 1])
def test_direction_jump_and_new_id(sign):
    model = history(sign)
    pose, obj, center, velocity = observation(.6, sign, jump=True)
    out = [obj]
    model.correct(out, .6, pose)
    fixed, = out
    assert fixed['track_id'] == 8 and fixed['velocity_valid']
    assert fixed['size_m'] == [4.2, 1.8, 1.25]
    np.testing.assert_allclose(fixed['center'][:2], center, atol=1e-6)
    np.testing.assert_allclose(fixed['velocity_mps'][:2], velocity, atol=1e-6)
    assert not obj['velocity_valid'] and obj['size_m'][0] == 3.2
    # 다음 장의 방향이 맞으면 속도만 복구한다.
    pose, obj, _, velocity = observation(.65, sign)
    obj.update(track_id=8, velocity_valid=False, velocity_mps=[0., 0., 0.])
    out = [obj]
    model.correct(out, .65, pose)
    assert out[0]['velocity_valid'] and out[0]['center'] == obj['center']
    np.testing.assert_allclose(out[0]['velocity_mps'][:2], velocity, atol=1e-6)


@pytest.mark.parametrize('settings,t,change', [
    (dict(count=5), .25, {}),
    (dict(valid=False), .6, {}),
    (dict(ego_rate=0.), .6, {}),
    ({}, .71, {}),
    ({}, .6, dict(classification='PEDESTRIAN')),
    ({}, .6, dict(confidence=.8)),
    ({}, .6, dict(velocity_valid=True, velocity_mps=[-9., 0., 0.])),
    ({}, .6, dict(velocity_valid=True, velocity_mps=[6., -3., 0.])),
    ({}, .6, dict(velocity_valid=True, velocity_mps=[0., 0., 0.])),
])
def test_insufficient_evidence_or_different_motion(settings, t, change):
    model = history(**settings)
    pose, obj, _, _ = observation(t, jump=True, ego_rate=settings.get('ego_rate', .18))
    obj.update(change)
    out = [obj]
    model.correct(out, t, pose)
    assert out[0] is obj


def test_competing_observations_do_not_share_velocity():
    model = history()
    pose, obj, _, _ = observation(.6, jump=True)
    other = dict(obj, track_id=9, center=[obj['center'][0]-.7, *obj['center'][1:]])
    out = [obj, other]
    model.correct(out, .6, pose)
    assert out[0] is obj and out[1] is other


def test_extrapolation_is_not_an_observation():
    model = history()
    pose, obj, _, _ = observation(.6, jump=True)
    out = [obj]
    model.correct(out, .6, pose, observed=set())
    assert out[0] is obj
    assert model.histories[0][-1][0] == pytest.approx(.55)


def test_real_lateral_displacement_not_pulled_back():
    model = history()
    pose, obj, _, _ = observation(.6, jump=True, lateral=-1.15)
    out = [obj]
    model.correct(out, .6, pose)
    assert out[0] is obj


def test_consistent_oblique_motion_keeps_measured_velocity():
    model = history()
    pose, obj, _, velocity = observation(.6, jump=True)
    obj.update(velocity_valid=True, velocity_mps=[velocity[0], velocity[1]-.25, 0.])
    out = [obj]
    model.correct(out, .6, pose)
    assert out[0]['yaw'] != obj['yaw']
    assert out[0]['velocity_mps'] == obj['velocity_mps']


def test_tracker_keeps_raw_observation_for_future_matching(monkeypatch):
    tracker = Tracker()
    for i in range(13):
        t = .05*i
        pose, obj, center, velocity = observation(t, jump=i == 12)
        raw = {k: v for k, v in obj.items()
               if k not in ('velocity_valid', 'velocity_mps', 'track_id')}
        monkeypatch.setattr('pbb_perception.lidar.clusters', lambda *args: [raw])
        fixed, = tracker.detect(np.empty((0, 3)), t, pose)
    assert tracker.previous[fixed['track_id']][0] is raw
    assert fixed['yaw'] != raw['yaw']
    np.testing.assert_allclose(fixed['center'][:2], center, atol=1e-6)
    np.testing.assert_allclose(fixed['velocity_mps'][:2], velocity, atol=1e-6)


@pytest.mark.parametrize('split', [False, True])
def test_lidar_end_face_and_two_partial_returns(split):
    tracker = Tracker()
    for i in range(13):
        t = .05*i
        pose, obj, center, velocity = observation(t)
        angle = math.remainder(obj['yaw'], math.pi)
        rear = center - rotation(angle) @ [2.1, 0.]
        axis = angle
        if i == 12:
            axis -= .43
            rear += [-.2, .32]
        if i == 12 and split:
            # 서로 떨어진 두 조각의 중심선이 차의 진행 방향과 다르다.
            xy = np.array([(d+x, y) for d in (.5, 2.7)
                           for x in np.linspace(-.6, .6, 13) for y in (-.14, 0., .14)])
        else:
            xy = np.array([(0., y) for y in np.linspace(-.9, .9, 19)])
        xy = xy @ rotation(axis).T + rear
        cloud = np.vstack([np.column_stack((xy, np.full(len(xy), z)))
                           for z in (.35, .85, 1.4)])
        fixed, = tracker.detect(cloud, t, pose)
    raw = tracker.previous[fixed['track_id']][0]
    assert raw['size_m'][0] == pytest.approx(3.2 if split else 4.3, abs=1e-4)
    assert abs(math.remainder(raw['yaw']-angle, math.pi)) > .4
    assert fixed['yaw'] == pytest.approx(angle, abs=1e-4)
    assert fixed['velocity_valid']
    # 끝면으로 추정한 길이 4.3m와 모의 차체 4.2m의 차이 절반만큼 허용한다.
    assert math.dist(fixed['center'][:2], center) < .051
    np.testing.assert_allclose(fixed['velocity_mps'][:2], velocity, atol=1e-4)
