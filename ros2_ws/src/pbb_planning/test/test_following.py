"""실시간 통신 없이 20Hz 간격과 차량 상자로 앞차·교차로 판단을 검사한다."""
import math

import pytest

from pbb_planning.planner import Planner
from pbb_planning.route import Road, Signal
from samples import obstacle, step, straight


@pytest.mark.parametrize('lag', [0, 2, 4])
def test_follow_stop_and_start(lag):
    p = Planner(straight(length=400), 30)
    x, v, lead, u = 5., 30/3.6, 39.75, 5.
    queue = [v]*lag
    previous = v
    for i in range(920):
        if 360 <= i < 540:
            u = max(0., u-.1)
        if i >= 620:
            u = min(6., u+.075)
        gap = lead-x-4.75
        car = obstacle(lead-x, vx=u)
        a = step(p, .05*i, x=x, speed=v, objects=[car])
        assert a.reason in ('FOLLOW', 'FOLLOW_CAR') and p.shift is None
        assert previous-a.speed <= .05*2.5+1e-8
        previous = a.speed
        if i < 360:
            assert gap >= max(8., 2*v)
        if i == 359:
            assert a.reason == 'FOLLOW_CAR' and v == pytest.approx(5., abs=.05)
        if 500 <= i < 620:
            assert v == a.speed == 0. and 6. <= gap <= 8. and a.stop
        queue.append(a.speed)
        dv = max(-.3, min(.1, queue.pop(0)-v))
        x += (v+dv/2)*.05
        v += dv
        lead += u*.05
    assert v == pytest.approx(6., abs=.05) and gap >= 2*v


def test_nearest_rear_and_cut_in_and_immediate_danger():
    p = Planner(straight(), 30)
    far = obstacle(41., track=2)
    near = obstacle(24., track=3)
    for i in range(4):
        a = step(p, .05*i, objects=[far, obstacle(24., -3., track=3)])
    assert p.following.vehicle.track == 2
    for i in range(4, 9):
        a = step(p, .05*i, objects=[far, near])
    assert p.following.vehicle.track == 3 and a.reason == 'FOLLOW_CAR'
    assert a.speed < 8. and not a.emergency
    a = step(p, .45, objects=[obstacle(8., track=4)])
    assert a.reason == 'OBSTACLE_BRAKE' and a.emergency


def test_queue_behind_red_then_release():
    route = straight()
    route.signals = [Signal('1', 45., route.point(45.))]
    p = Planner(route, 30)
    for i in range(5):
        a = step(p, i*.05, x=25., speed=0., color=1,
                 objects=[obstacle(12.5, valid=False)])
    assert a.reason == 'FOLLOW_CAR' and a.speed == 0.
    assert a.stop[0]-.8 == pytest.approx(25.55)
    assert p.lights.waiting == 45.
    for i in range(5, 18):
        a = step(p, i*.05, x=25., speed=0., color=1,
                 objects=[obstacle(12.5+(i-4)*.2, vx=4.)])
    assert a.reason == 'RED_LIGHT' and a.stop == route.point(45.) and a.speed > 0.
    a = step(p, .9, x=25., speed=0., color=3, objects=[obstacle(15.3, vx=4.)])
    assert a.reason == 'FOLLOW_CAR' and a.speed > 0. and a.stop is None


def test_nearer_red_line_wins():
    route = straight()
    route.signals = [Signal('1', 24., route.point(24.))]
    p = Planner(route, 30)
    for i in range(5):
        a = step(p, i*.05, speed=5., color=1, objects=[obstacle(36.)])
        assert a.reason == 'RED_LIGHT' and a.stop == route.point(24.)


def test_adjacent_opposite_rear_and_parked_rows_are_not_leads():
    p = Planner(straight(), 30)
    cars = [obstacle(21., 3.5, vx=-6.), obstacle(20., -3.5, vx=3., track=2),
            obstacle(-10., vx=7., track=3)]
    for i in range(8):
        assert step(p, i*.05, objects=cars).reason == 'FOLLOW'
    parked = [obstacle(x, y, track=k+10)
              for k, (x, y) in enumerate((x, y) for x in (5, 12, 20) for y in (-2.9, 3.5))]
    for i in range(8, 16):
        assert step(p, i*.05, objects=parked).reason == 'FOLLOW'
        assert p.following.vehicle is None


def test_one_scan_repeated_and_lane_edge_jitter_do_not_create_lead():
    p = Planner(straight(), 30)
    assert step(p, objects=[obstacle(23.)]).reason == 'FOLLOW'
    assert p.step(.05).reason == 'FOLLOW'
    for i in range(2, 10):
        assert step(p, i*.05, objects=[obstacle(23., -1.7)]).reason == 'FOLLOW'


def test_spurious_reverse_speed_on_confirmed_lead_and_short_dropout():
    p = Planner(straight(), 30)
    for i in range(20):
        obj = obstacle(22.+.15*i, vx=-4. if i in (5, 6, 7) else 3.)
        a = step(p, i*.05, objects=[] if 10 <= i <= 12 else [obj])
        if i > 1:
            assert a.reason == 'FOLLOW_CAR' and p.oncoming_since is None


def test_crossing_vehicle_then_clear():
    route = straight()
    route.roads[20:41] = [Road(junction=True)]*21
    p = Planner(route, 30)
    for i in range(5):
        car = obstacle(25., -6.+i*.25, vy=5.)
        car.pose.orientation.z = car.pose.orientation.w = math.sqrt(.5)
        a = step(p, i*.05, speed=5., objects=[car])
    assert a.reason == 'CROSS_TRAFFIC' and a.stop and not a.emergency
    for i in range(5, 23):
        car = obstacle(8., -6.+i*.25, vy=5.)
        car.pose.orientation.z = car.pose.orientation.w = math.sqrt(.5)
        a = step(p, i*.05, x=22., speed=0., objects=[car])
    assert a.reason == 'CROSS_TRAFFIC' and not a.speed and not a.emergency
    for i in range(23, 45):
        car = obstacle(8., -6.+i*.25, vy=5.)
        car.pose.orientation.z = car.pose.orientation.w = math.sqrt(.5)
        a = step(p, i*.05, x=22., speed=0., objects=[car])
    assert a.reason == 'FOLLOW' and a.speed > 0.


def test_crossing_stop_and_release_in_motion():
    route = straight(length=150)
    route.roads[28:41] = [Road(junction=True)]*13
    p = Planner(route, 30)
    x, v = 5., 7.
    waiting = 0
    for i in range(300):
        # 교차 차량이 중앙에서 잠시 멈췄다가 반대쪽으로 빠져나간다.
        y = min(0., -8.+.2*i)+max(0., (i-210)*.2)
        car = obstacle(35.-x, y, vy=0. if y == 0. else 4.)
        car.pose.orientation.z = car.pose.orientation.w = math.sqrt(.5)
        a = step(p, i*.05, x=x, speed=v, objects=[car])
        assert not a.emergency and p.shift is None
        if abs(y) < 3.45:
            assert x+2.5 < 35.-.95
            if v == 0.:
                assert a.reason == 'CROSS_TRAFFIC' and a.speed == 0.
                waiting += 1
        dv = max(-.3, min(.1, a.speed-v))
        x += (v+dv/2)*.05
        v += dv
    assert waiting >= 20 and x > 35. and v > 4.


def test_stationary_edge_with_small_apparent_motion_is_not_crossing():
    route = straight()
    route.roads[20:41] = [Road(junction=True)]*21
    p = Planner(route, 30)
    for i in range(8):
        car = obstacle(20., -4.6+.13*(i % 2), valid=False)
        assert step(p, i*.05, objects=[car]).reason == 'FOLLOW'


@pytest.mark.parametrize('known', [False, True])
def test_duplicate_id_cannot_mix_adjacent_and_oncoming_vehicle(known):
    p = Planner(straight(), 30)
    if known:
        for t in (0., .05):
            step(p, t, objects=[obstacle(24.)])
        assert p.following.vehicle is not None
    for i in range(3):
        a = step(p, .1+i*.05, objects=[obstacle(15., -3.), obstacle(35.-.2*i, vx=-4.)])
        assert p.following.vehicle is None
    assert a.reason == ('ONCOMING_AVOID' if known else 'ONCOMING_YIELD')
