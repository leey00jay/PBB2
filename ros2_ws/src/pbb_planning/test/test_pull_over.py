"""제어의 정지 유지 구간과 갓길의 일시적인 라이다 관측."""
import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Mode, Planner, Pose
from pbb_planning.route import Signal
from samples import obstacle, perception, step, straight


def approach():
    p = Planner(straight(), 30)
    p.shift, p.goal = Shift(10., 24., 2.65), 29.
    return p


@pytest.mark.parametrize('remaining, y, speed, stopped', [
    (.93, -2.65, .0, True), (1.30, -2.65, .09, True),
    (1.31, -2.65, .0, False), (.93, -2.65, .1, False), (.93, 0., .0, False),
])
def test_stop_needs_distance_alignment_and_stationary_odometry(remaining, y, speed, stopped):
    p = approach()
    for i in range(21):
        a = step(p, i*.05, x=29.-remaining, y=y, speed=speed, camera=3)
        assert a.hazards and a.mode == Mode.MINIMAL_RISK_STOP
        assert a.stop == (29., -2.65, 0.)
        if i < 20 or not stopped:
            assert a.reason == 'CAMERA_FAILED_PULL_OVER' and a.speed > 0.
        else:
            assert a.reason == 'CAMERA_FAILED_STOP' and a.speed == 0.
    if stopped:
        assert step(p, 1.05, x=27.5, y=y, speed=0., camera=1).speed == 0.


def test_gap_and_repeated_pose_do_not_count_as_standstill():
    p = approach()
    for i in range(21):
        if 5 <= i <= 9:
            p.on_perception(perception(i*.05, camera=3))
            assert p.step(i*.05).speed > 0.
        else:
            assert step(p, i*.05, x=28., y=-2.65, speed=0., camera=3).speed > 0.
    assert step(p, 1.05, x=28., y=-2.65, speed=.15).speed > 0.
    for i in range(22, 42):
        assert step(p, i*.05, x=28., y=-2.65, speed=0.).speed > 0.
    assert step(p, 2.10, x=28., y=-2.65, speed=0.).reason == 'CAMERA_FAILED_STOP'


@pytest.mark.parametrize('distance', [3.2, 3.7, 3.71])
def test_red_light_margin_and_green_release(distance):
    route = straight()
    route.signals = [Signal('1', 40., route.point(40.))]
    p = Planner(route, 30)
    for i in range(24):
        a = step(p, i*.05, x=40.-distance, speed=0., color=1)
        assert a.reason == 'RED_LIGHT' and a.stop == (40., 0., 0.)
        assert (a.speed == 0.) == (distance <= 3.2 or (i >= 20 and distance <= 3.7))
    assert step(p, 1.2, x=40.-distance, speed=0., color=3).reason == 'FOLLOW'


def fragment(x=18., y=-2.65, kind=0, vy=0., width=.15, track=1):
    item = obstacle(x, y, kind=kind, vy=vy, track=track)
    item.size_m.x, item.size_m.y = 1.2, width
    return item


def observe(p, t, *items, speed=4.):
    return step(p, t, x=11., speed=speed, camera=3, objects=items)


def test_distant_fragment_keeps_path_even_on_reused_scan():
    p = approach()
    a = observe(p, 0.)
    b = observe(p, .05, fragment())
    assert a == b and b.speed > 0.
    p.on_pose(Pose(.1, 11., 0., 0., 4.))
    assert p.step(.1) == a
    assert observe(p, .15) == a
    assert observe(p, .2, fragment(track=2)) == a
    assert observe(p, .25, fragment(track=3)).reason == 'SHOULDER_BLOCKED'


def test_stale_fragment_cannot_extend_grace():
    p = approach()
    assert observe(p, 0., fragment()).speed > 0.
    p.on_pose(Pose(.15, 11., 0., 0., 4.))
    assert p.step(.15).reason == 'SHOULDER_BLOCKED'


@pytest.mark.parametrize('item', [
    fragment(kind=1), fragment(kind=2), fragment(kind=3), fragment(kind=4),
    fragment(vy=.1), fragment(width=.35), fragment(x=8., y=-2.),
])
def test_identified_moving_growing_or_close_is_not_deferred(item):
    p = approach()
    a = observe(p, 0., fragment(), item)
    assert a.reason == 'SHOULDER_BLOCKED' and a.speed == 0. and a.hazards


def test_urgent_precedes_fragment_and_horn_is_preserved():
    for kind in (0, 2):
        a = observe(approach(), 0., fragment(6., -1., kind))
        assert a.emergency and a.hazards and a.horn == (kind == 2)


def test_only_continuous_clear_scans_release_blocked_path():
    p = approach()
    a = observe(p, 0., fragment())
    for i in range(1, 12):
        h = observe(p, i*.05, fragment(), speed=0.)
        assert h.reason == 'SHOULDER_BLOCKED' and h.speed == 0. and not p.parked
    assert observe(p, .6, speed=0.).speed == 0.
    for i in range(13, 20):
        p.on_pose(Pose(i*.05, 11., 0., 0., 0.))
        assert p.step(i*.05).speed == 0.
    for i in range(20, 26):
        assert observe(p, i*.05, speed=0.).speed == 0.
    assert observe(p, 1.3, fragment(), speed=0.).speed == 0.
    for i in range(27, 33):
        assert observe(p, i*.05, speed=0.).speed == 0.
    resumed = observe(p, 1.65, speed=0.)
    assert resumed.speed > 0. and resumed.stop == a.stop and resumed.hazards


def test_no_initial_space_can_recover_but_no_shoulder_stays_stopped():
    cars = [obstacle(x, -2.8, track=x) for x in range(6, 46, 5)]
    for width in (0., 2.):
        p = Planner(straight(shoulder=width), 30)
        h = observe(p, 0., *cars)
        assert h.speed == 0. and h.hazards
        for i in range(1, 7):
            assert observe(p, i*.05, speed=0.).speed == 0.
        a = observe(p, .35, speed=0.)
        assert (a.speed > 0.) == bool(width)


def test_growing_fragment_and_lidar_failure_prevent_restart():
    p = approach()
    assert observe(p, 0., fragment()).speed > 0.
    assert observe(p, .05, fragment(width=.4)).reason == 'SHOULDER_BLOCKED'
    assert observe(p, .10, speed=0.).speed == 0.
    a = step(p, .15, x=11., camera=3, lidar=3, speed=0.)
    assert a.reason == 'BOTH_FAILED' and a.hazards
    for i in range(4, 20):
        assert observe(p, i*.05, speed=0.).speed == 0.


def test_single_fragment_during_entry_then_early_stop():
    p = approach()
    a = observe(p, 0., fragment())
    assert a.reason == 'CAMERA_FAILED_PULL_OVER' and a.speed > 0.
    for i in range(1, 86):
        x = 11.+.2*i
        b = step(p, i*.05, x=x, y=-p.shift(x), speed=4., camera=3)
        assert b.speed > 0. and b.stop == a.stop and b.hazards
    for i in range(86, 107):
        b = step(p, i*.05, x=28., y=-2.65, speed=0., camera=3)
    assert b.reason == 'CAMERA_FAILED_STOP' and b.speed == 0. and b.stop == a.stop
