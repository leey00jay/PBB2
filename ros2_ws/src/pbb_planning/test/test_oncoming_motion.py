"""역주행 접근량 검증과 갓길 대기 종료."""
import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Planner
from samples import obstacle, step, straight


@pytest.mark.parametrize('reported,actual', [(-2., 0.), (-2., -2.), (-9., 0.),
                                             (-9., 3.), (-9., -1.), (-5., -15.)])
def test_ego_motion_or_speed_error_cannot_start_avoidance(reported, actual):
    p = Planner(straight(length=200), 50)
    for i in range(20):
        t = i*.05
        # 자차가 10m/s로 전진한다. 정지한 차도 상대 간격은 그만큼 줄어든다.
        obj = obstacle(60.+(actual-10.)*t, vx=reported)
        step(p, t, x=5.+10.*t, speed=10., objects=[obj])
        assert p.oncoming_since is None and p.shift is None


@pytest.mark.parametrize('kmh', [30., 35., 40.])
def test_true_approach_first_three_ticks_with_moving_ego(kmh):
    p = Planner(straight(shoulder=2.635, length=200), 50)
    v = 50/3.6
    for i in range(3):
        t = i*.05
        gap = 70.-(v+kmh/3.6)*t
        a = step(p, t, x=5.+v*t, speed=v, objects=[obstacle(gap, vx=-kmh/3.6)])
        assert a.reason == ('ONCOMING_AVOID' if i == 2 else 'FOLLOW')
    assert 65. <= gap <= 69. and p.track == 1


def waiting():
    p = Planner(straight(length=200), 30)
    p.shift, p.goal = Shift(10., 24., 2.65), 29.8
    p.track, p.oncoming_since = 21, -5.
    return p


def at_stop(p, t, objects=(), d=2.65):
    return step(p, t, x=29., y=-d, speed=0., objects=objects)


@pytest.mark.parametrize('vs', [None, 0., -2., -9., 3.])
def test_missing_or_not_approaching_releases_at_deadline(vs):
    p = waiting()
    for i in range(211):
        t = i*.05
        cars = [] if vs is None else [obstacle(30.+max(vs, 0.)*t, 2.65, vx=vs, track=21)]
        a = at_stop(p, t, cars)
        if i < 210:
            assert not a.speed
            assert a.reason == ('WAIT_PASS' if i < 150 else 'RETURN_PREP' if i < 170
                                else 'RETURN_SIGNAL')
    assert a.reason == 'RETURN_LANE' and a.speed and not a.hazards and a.turn_signal == 1
    assert p.returning and not p.passed


def test_timeout_does_not_force_merge_through_blocked_lane():
    p = waiting()
    for i in range(210):
        assert not at_stop(p, i*.05).speed
    a = at_stop(p, 10.5, [obstacle(9., 2.65, track=23)])
    assert a.reason == 'RETURN_SIGNAL' and not a.speed and a.turn_signal == 1 and not a.hazards
    assert at_stop(p, 10.55).reason == 'RETURN_LANE'


def test_timeout_uses_actual_lateral_position_if_short_of_shoulder():
    p = waiting()
    assert at_stop(p, 0., d=2.).reason == 'WAIT_PASS'
    for i in range(1, 210):
        assert not at_stop(p, i*.05, d=2.).speed
    assert at_stop(p, 10.5, d=2.).reason == 'RETURN_LANE'
    assert p.shift(29.) == 2.


def test_vehicle_approaching_at_timeout_still_has_priority():
    p = waiting()
    at_stop(p, 0.)
    for i in range(21):
        a = at_stop(p, 10.+i*.05, [obstacle(42.-.45*i, 2.65, vx=-9., track=55)])
        assert a.reason == 'WAIT_PASS' and not a.speed
    assert at_stop(p, 11.05, [obstacle(-6., 2.65, vx=-9., track=55)]).reason == 'RETURN_PREP'
    for i in range(1, 60):
        assert not at_stop(p, 11.05+i*.05).speed
    assert at_stop(p, 14.05).reason == 'RETURN_LANE'


def test_no_space_releases_when_only_velocity_keeps_indicating_approach():
    p = Planner(straight(shoulder=0.), 50)
    for i in range(24):
        car = obstacle(60.-.45*min(i, 2), vx=-9.)
        a = step(p, i*.05, speed=10., objects=[car])
        if i == 2:
            assert a.reason == 'NO_SPACE'
    assert p.oncoming_since is None and a.reason == 'FOLLOW'
