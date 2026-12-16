"""보행자 첫 실측과 재검출 사이에 라이다 스캔 한두 장이 비는 경우."""
import math

import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation


EMPTY = np.empty((0, 3), dtype=np.float32)


def observe(tracker, t, *, visible=True, speed=(0., 2.), height=1.6, offset=0.):
    # 자차는 전진·회전하고 보행자는 지도상 일정한 속도로 걷는다.
    pose = (10*t, .2*t, 0., .12*t)
    center = np.array([25., -2.+offset]) + np.asarray(speed)*t
    local = rotation(-pose[3]) @ (center-pose[:2])
    points = np.array([[*local, .32], [*local, height]], dtype=np.float32)
    return tracker.detect(points if visible else EMPTY, t, pose)


@pytest.mark.parametrize('missed', [1, 2])
@pytest.mark.parametrize('speed', [(0., 2.), (0., -1.5), (1.5, 0.)])
def test_same_pedestrian_velocity_on_return(missed, speed):
    tracker = Tracker()
    first, = observe(tracker, 0., speed=speed)
    assert not first['velocity_valid']
    for i in range(1, missed+1):
        assert observe(tracker, .05*i, visible=False) == []
    t = .05*(missed+1)
    person, = observe(tracker, t, speed=speed)
    assert person['classification'] == 'PEDESTRIAN'
    assert person['track_id'] == first['track_id']
    assert person['velocity_valid']
    np.testing.assert_allclose(person['velocity_mps'][:2], rotation(-.12*t) @ speed, atol=1e-4)
    # 두 실측으로 외삽한 물체를 새로 발행하지 않는다.
    assert not tracker.previous[person['track_id']][0]['velocity_valid']
    assert observe(tracker, t+.05, visible=False) == []


@pytest.mark.parametrize('misses,end,expected', [
    ([], .05, False),
    ([], .15, False),
    ([.05], .1, True),
    ([.05, .15], .25, True),
    ([.05, .15], .251, False),
    ([.05, .1, .15], .2, False),
])
def test_only_one_or_two_intervening_scans(misses, end, expected):
    tracker = Tracker()
    first, = observe(tracker, 0.)
    for stamp in misses:
        assert observe(tracker, stamp, visible=False) == []
    person, = observe(tracker, end)
    assert person['track_id'] == first['track_id']
    assert person['velocity_valid'] is expected


@pytest.mark.parametrize('speed,height', [
    ((0., 0.), 1.6), ((0., 4.), 1.6), ((0., 2.), 1.1), ((2., 0.), 1.05)
])
def test_uncertain_fragment_or_speed_waits_for_more_evidence(speed, height):
    tracker = Tracker()
    observe(tracker, 0., speed=speed, height=1.1 if speed == (0., 2.) else 1.6)
    assert observe(tracker, .05, visible=False) == []
    person, = observe(tracker, .1, speed=speed, height=height)
    assert person['classification'] == 'PEDESTRIAN'
    assert not person['velocity_valid']


def test_new_id_does_not_borrow_previous_velocity():
    tracker = Tracker()
    first, = observe(tracker, 0.)
    assert observe(tracker, .05, visible=False) == []
    person, = observe(tracker, .1, offset=3.)
    assert person['track_id'] != first['track_id']
    assert not person['velocity_valid']


def test_sparse_observations_at_different_heights():
    tracker = Tracker()
    first, = observe(tracker, 0., height=.95)
    assert observe(tracker, .05, visible=False) == []
    person, = observe(tracker, .1)
    assert first['confidence'] == person['confidence'] == .1
    assert person['velocity_valid']
    assert math.hypot(*person['velocity_mps'][:2]) == pytest.approx(2., abs=1e-4)


def test_filtered_first_fragment_is_not_a_pedestrian_sample():
    class Edge:
        def keep(self, xy):
            return xy[:, 1] >= -2.1

    tracker = Tracker(Edge())
    first, = observe(tracker, 0.)
    assert first['classification'] == 'UNKNOWN'
    assert observe(tracker, .05, visible=False) == []
    current, = observe(tracker, .1)
    assert current['classification'] == 'PEDESTRIAN'
    assert current['track_id'] == first['track_id']
    assert not current['velocity_valid']


def test_two_close_observations_still_require_a_third():
    tracker = Tracker()
    first, = observe(tracker, 0.)
    second, = observe(tracker, .05)
    third, = observe(tracker, .1)
    assert not first['velocity_valid'] and not second['velocity_valid']
    assert third['velocity_valid']
