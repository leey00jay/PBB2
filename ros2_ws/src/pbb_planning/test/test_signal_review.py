"""실제 황색 수신의 근접 통과와 충분한 거리가 있을 때의 정지를 함께 보호한다."""
import pytest

from pbb_planning.planner import Mode, Planner
from pbb_planning.route import Signal
from samples import step, straight


@pytest.mark.parametrize('distance,speed', [(3.5851032663,5.546),(3.2996622405,5.655)])
def test_recorded_yellow_dilemma_distance(distance, speed):
    # orch_full1: 기록의 source_perception_id가 최초 황색을 소비한 순간.
    route = straight()
    route.signals = [Signal('1',40.,route.point(40.))]
    planner = Planner(route,30)
    plan = step(planner,x=40.-distance,speed=speed,color=2)
    assert plan.mode == Mode.FOLLOW and plan.stop is None and plan.speed > 0.
    # 이미 교차로에 접근한 통과 판단은 뒤늦은 신호 누락으로 흔들리지 않는다.
    assert step(planner,.05,x=40.-distance+.25,speed=speed,color=0).mode == Mode.FOLLOW


def test_yellow_with_stopping_room_remains_stop_until_green():
    route = straight()
    route.signals = [Signal('1',40.,route.point(40.))]
    planner = Planner(route,30)
    initial = step(planner,x=15.,speed=8.,color=2)
    assert initial.reason == 'YELLOW_LIGHT' and initial.stop == (40.,0.,0.)
    assert 0 < initial.speed <= 30/3.6
    # 정지 중에는 나중에 거리 경계 안에 와도 통과로 바꾸지 않는다.
    approaching = step(planner,.1,x=32.,speed=8.,color=2)
    assert approaching.reason == 'YELLOW_LIGHT' and approaching.stop == initial.stop
    red = step(planner,.2,x=36.8,speed=0.,color=1)
    assert red.reason == 'RED_LIGHT' and red.speed == pytest.approx(0.,abs=1e-6)
    assert step(planner,.3,x=36.8,speed=0.,color=3).mode == Mode.FOLLOW


def two_signals():
    route = straight()
    route.signals = [Signal('1', 40., route.point(40.)), Signal('2', 80., route.point(80.))]
    return Planner(route, 30)


@pytest.mark.parametrize('distance,speed', [(1.9, 2.1), (3.2, 0.), (10., 6.)])
def test_green_pass_survives_loss_even_if_vehicle_later_stops(distance, speed):
    p = two_signals()
    x = 40.-distance
    assert step(p, x=x, speed=speed, color=3).mode == Mode.FOLLOW
    assert p.lights.passing == 40.
    for t in (.05, .5, 2.):
        a = step(p, t, x=x+.1, speed=0.)
        assert a.reason == 'FOLLOW' and a.stop is None and a.speed > 0.
    # 같은 경로의 다음 정지선에는 통과 기록을 넘기지 않는다.
    for t, pos in [(4., 45.), (6., 60.), (8., 77.)]:
        a = step(p, t, x=pos, speed=0.)
    assert a.reason == 'LIGHT_UNKNOWN' and a.stop == (80., 0., 0.)


def test_loss_on_tick_entering_stopping_distance():
    p = two_signals()
    step(p, x=28., speed=6., color=3)
    assert p.lights.passing is None
    a = step(p, .05, x=28.3, speed=6.)
    assert p.lights.passing == 40. and a.reason == 'FOLLOW'


@pytest.mark.parametrize('initial', [0, 3])
def test_unknown_from_far_or_lost_while_still_able_to_stop(initial):
    p = two_signals()
    step(p, x=5., speed=8., color=initial)
    assert step(p, .05, x=5.4, speed=8.).reason == 'FOLLOW'
    for t, x, v in [(2., 20., 8.), (3., 27., 6.), (6., 36.8, 0.)]:
        a = step(p, t, x=x, speed=v)
        assert a.reason == 'LIGHT_UNKNOWN' and a.stop == (40., 0., 0.)
    assert a.speed == 0. and p.lights.passing is None


@pytest.mark.parametrize('lost', [False, True])
@pytest.mark.parametrize('x,color,expected', [
    (15., 2, 'YELLOW_LIGHT'), (33., 2, 'FOLLOW'), (33., 1, 'RED_LIGHT'),
    (36.8, 1, 'RED_LIGHT')])
def test_real_light_change_overrides_green_pass(x, color, expected, lost):
    p = two_signals()
    step(p, x=x, speed=6., color=3)
    if lost:
        assert step(p, .05, x=x+.1, speed=6.).reason == 'FOLLOW'
    a = step(p, .1, x=x+.2, speed=6., color=color)
    assert a.reason == expected
    if expected == 'FOLLOW':
        assert step(p, .15, x=x+.3, speed=6., color=1).reason == 'FOLLOW'
    else:
        assert p.lights.passing is None and a.stop == (40., 0., 0.)
        assert step(p, .15, x=x+.3, speed=6.).reason == 'LIGHT_UNKNOWN'


def test_stale_or_unrelated_green_cannot_start_pass():
    for kw in [dict(light_id='2'), dict(image_time=0.)]:
        p = two_signals()
        a = step(p, .5, x=37., speed=2., color=3, **kw)
        assert a.reason == 'LIGHT_UNKNOWN' and p.lights.passing is None
