"""갓길 끝에 정지한 물체를 늦게 발견한 경우."""
import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Planner
from samples import obstacle, step, straight


def entering():
    p = Planner(straight(shoulder=2.7), 30)
    p.shift, p.goal = Shift(10., 24., 3.), 29.
    return p


def post(x=11., near=29., kind=0, valid=False, vx=0., vy=0., track=1):
    item = obstacle(near+.2-x, -3.6, kind=kind, valid=valid, vx=vx, vy=vy, track=track)
    item.size_m.x, item.size_m.y = .4, 1.2
    return item


@pytest.mark.parametrize('kind,valid,vx', [(0, False, 5.), (1, True, 0.), (4, True, 0.)])
def test_nearest_static_edge_shortens_stop_without_extending_again(kind, valid, vx):
    p = entering()
    first = post(kind=kind, valid=valid, vx=vx)
    further = post(near=30., track=2)
    a = step(p, x=11., speed=4.2, camera=3, objects=[further, first])
    assert a.reason == 'CAMERA_FAILED_PULL_OVER' and a.hazards
    assert p.goal == pytest.approx(25.) and a.stop == pytest.approx((25., -3., 0.))
    assert p.shift.start == 10. and p.shift.end == 18. and a.speed == 2.
    assert step(p, .05, x=11.2, speed=4.).stop == a.stop
    assert step(p, 4., x=23.2, y=-3., speed=1.5).speed == pytest.approx(1.6**.5)
    for i in range(21):
        parked = step(p, 5.+i*.05, x=24., y=-3., speed=0.,
                      objects=[post(x=24.)])
    assert parked.reason == 'CAMERA_FAILED_STOP' and parked.hazards and not parked.speed


@pytest.mark.parametrize('item', [post(kind=2), post(kind=3), post(valid=True, vx=.1),
                                  post(valid=True, vy=-.1)])
def test_moving_or_vulnerable_blocker_prevents_shortening(item):
    p = entering()
    a = step(p, x=11., speed=4., camera=3, objects=[post(track=2), item])
    assert a.reason == 'SHOULDER_BLOCKED' and not a.speed and a.hazards
    assert p.goal == 29. and p.shift.end == 24.


@pytest.mark.parametrize('x,near', [(11., 23.), (11., 27.9), (17., 29.)])
def test_goal_before_end_or_too_little_braking_distance(x, near):
    p = entering()
    a = step(p, x=x, speed=4.2, camera=3, objects=[post(x, near)])
    assert a.reason == 'SHOULDER_BLOCKED' and a.speed == 0.
    assert p.goal == 29. and p.shift.end == 24.


def test_new_curve_must_be_clear_and_cannot_replace_a_turn_in_progress():
    p = entering()
    side = post(near=14., track=2)
    side.size_m.y = .3
    a = step(p, x=11., speed=4., camera=3, objects=[post(near=28.5), side])
    assert a.reason == 'SHOULDER_BLOCKED' and p.goal == 29. and p.shift.end == 24.
    p = entering()
    b = step(p, x=14., y=-.5, speed=3., camera=3, objects=[post(14., 31.)])
    assert b.speed > 0. and p.shift.end == 24. and p.goal == pytest.approx(27.)


def test_initial_search_keeps_extra_margin_in_front_of_static_box():
    p = Planner(straight(shoulder=2.7), 30)
    a = step(p, x=5., speed=4.25, camera=3, objects=[post(5., 28.2)])
    assert a.reason == 'CAMERA_FAILED_PULL_OVER'
    assert p.goal == pytest.approx(24.2) and p.shift.end == pytest.approx(19.2)
    assert p.shift.start >= p.s and a.speed == pytest.approx(15/3.6)
