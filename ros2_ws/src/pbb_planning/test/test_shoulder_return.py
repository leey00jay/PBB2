"""주차열 사이 대피 및 실제 정차 위치에서의 재검사."""
import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Planner
from pbb_planning.route import Signal
from samples import obstacle, step, straight


def test_approaching_car_before_distant_red():
    route = straight(shoulder=2.63)
    route.signals = [Signal('1', 53., route.point(53.))]
    p = Planner(route, 30)
    left = [obstacle(x, 3., track=x) for x in (6, 13, 20)]
    right = [obstacle(x, -3., track=x) for x in (7, 14)]
    assert step(p, objects=left+right).reason == 'FOLLOW'
    for i in range(1, 24):
        assert step(p, .05*i, objects=left).reason == 'FOLLOW'
    a = step(p, 1.2, color=1, objects=left+[obstacle(49., valid=False)])
    assert a.reason == 'RED_LIGHT' and a.speed == 30/3.6
    for t in (1.25, 1.3):
        assert step(p, t, color=1, objects=left+[obstacle(48.8-5.*(t-1.25), vx=-5.)]).reason == 'RED_LIGHT'
    b = step(p, 1.35, color=1, objects=left+[obstacle(48.3, vx=-5.)])
    assert b.reason == 'ONCOMING_AVOID' and b.speed == 15/3.6
    assert p.shift.start == p.s and p.shift.distance == 3.
    assert p.goal-.8-p.shift.end >= 4.
    assert p.goal-.8+p.shift.back_length+3.2 < 53.


def stopped():
    p = Planner(straight(), 30)
    p.shift, p.goal = Shift(10., 24., 2.65), 29.8
    # 실제 정지 표본을 충분히 채운 뒤 통과 확인과 복귀 경로 검사를 분리한다.
    p.track = 100
    for i in range(-5, 0):
        assert waiting_step(p, i*.05, None).reason == 'WAIT_PASS'
    p.passed = True
    return p


def waiting_step(p, t, gap):
    objects = [obstacle(gap, -.25)] if gap else []
    return step(p, t, x=29., y=-2.65, speed=0., objects=objects)


def signal_then_leave(p, start, gap=None):
    for i in range(60):
        a = waiting_step(p, start+i*.05, gap)
        assert not a.speed and not a.hazards and a.turn_signal == int(i >= 20)
    return waiting_step(p, start+3., gap)


@pytest.mark.parametrize('gap,length', [(25., 14.), (21., 10.), (16., 10.), (14.2, 8.)])
def test_parked_ahead_reserved_return(gap, length):
    p = stopped()
    a = signal_then_leave(p, 0., gap)
    assert a.reason == 'RETURN_LANE' and p.shift.back_length == length
    assert a.speed == (2. if length < 14. else 15/3.6)
    assert p.shift(29.) == 2.65 and p.shift(29.+length) == 0.


def test_blocked_then_recheck():
    p = stopped()
    assert waiting_step(p, 0., 10.).reason == 'WAIT_PASS'
    assert signal_then_leave(p, .05).reason == 'RETURN_LANE'
    parked = obstacle(14.2, .5)
    parked.size_m.y = 2.8
    a = step(p, 3.1, x=29., y=-2.65, speed=0., objects=[parked])
    assert a.reason == 'RETURN_LANE' and a.speed == 2. and p.shift.back_length == 8.


def test_recheck_stop_line_before_return():
    p = stopped()
    p.route.signals = [Signal('1', 40., p.route.point(40.))]
    assert waiting_step(p, 0., None).reason == 'WAIT_PASS'
    assert not p.returning


def test_unrelated_rear_track_does_not_release_wait():
    p = stopped()
    p.passed = False
    for t in (0., .05):
        a = step(p, t, x=29., y=-2.65, speed=0.,
                 objects=[obstacle(-22., 2.65, vx=-2., track=101)])
        assert a.reason == 'WAIT_PASS' and not p.passed
    for t, x, reason in [(.1, -4., 'WAIT_PASS'), (.15, -5., 'WAIT_PASS'), (.2, -6., 'RETURN_PREP')]:
        a = step(p, t, x=29., y=-2.65, speed=0.,
                 objects=[obstacle(x, 2.65, vx=-4., track=102)])
        assert a.reason == reason
    for i in range(1, 61):
        a = waiting_step(p, .2+.05*i, None)
        assert bool(a.speed) == (i == 60)
    assert a.reason == 'RETURN_LANE'


def test_creeping_after_stop_requires_fresh_stop_before_return():
    p = stopped()
    assert step(p, 0., x=29., y=-2.65, speed=1.).reason == 'WAIT_PASS'
    assert not p.returning
    assert waiting_step(p, .05, 10.).reason == 'WAIT_PASS'
    assert step(p, .6, x=29.2, y=-2.65, speed=.8).reason == 'WAIT_PASS'
    for i in range(65):
        a = step(p, .65+.05*i, x=29.2, y=-2.65, speed=0.)
        assert a.reason == ('WAIT_PASS' if i < 4 else 'RETURN_PREP' if i < 24 else
                            'RETURN_SIGNAL' if i < 64 else 'RETURN_LANE')
    assert p.shift.back == 29.2


def test_parked_vehicle_outside_lane_does_not_confirm_oncoming():
    p = Planner(straight(), 30)
    step(p, objects=[obstacle(40., -2.8, valid=False)])
    for t in (.05, .1):
        assert step(p, t, objects=[obstacle(39.-5.*t, -1.7, vx=-5.)]).reason == 'FOLLOW'
    assert step(p, .15, objects=[obstacle(39.-5.*.15, -1.7, vx=-5.)]).reason == 'ONCOMING_YIELD'


def test_shoulder_ends_near_actual_stop():
    from pbb_planning.route import Road
    p = stopped()
    p.route.roads[36] = Road(junction=True)
    assert waiting_step(p, 0., None).reason == 'WAIT_PASS'
    assert not p.returning


@pytest.mark.parametrize('blocker,expected', [('clear', 2.5), ('shoulder', 2.), ('lane', 2.), ('signal', 2.)])
def test_ten_metre_return_requires_braking_space(blocker, expected):
    p = stopped()
    p.shift = Shift(10., 24., 2.65, high_speed_entry=True)
    # 정지선까지 16m면 10m 경로는 가능하지만 그 너머 3.25m의 추가 여유는 없다.
    line = 45. if blocker == 'signal' else 48.
    p.route.signals = [Signal('1', line, p.route.point(line))]
    objects = []
    if blocker in ('shoulder', 'lane'):
        objects = [obstacle(17., 0. if blocker == 'shoulder' else 2.65)]
    for i in range(61):
        a = step(p, i*.05, x=29., y=-2.65, speed=0., objects=objects)
        if i < 60:
            assert not a.speed
    assert p.shift.back_length == 10. and a.speed == expected
