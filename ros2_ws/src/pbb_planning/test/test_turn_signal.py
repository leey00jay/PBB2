"""S3 정차 전후 등화와 일반 횡이동, 급제동·고장 우선순위."""
import json
import math

import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Mode, Planner, Pose
from pbb_planning.planning_log import plan_line
from samples import obstacle, perception, step, straight


def lights(p, plan):
    record = json.loads(plan_line(p, plan, p.last_time, 1, 1))
    assert record['turn_signal'] == plan.turn_signal
    assert record['hazard_lights'] == plan.hazards
    return plan.hazards, plan.turn_signal


@pytest.mark.parametrize('offset,expected', [(3., 2), (-3., 1)])
def test_shift_direction_and_priority(offset, expected):
    p = Planner(straight(), 30)
    assert lights(p, step(p, confidence=.9)) == (False, 0)
    shift = Shift(5., 19., offset)
    a = p.plan(Mode.AVOID, 'LANE_CHANGE', 3., offset=shift)
    assert lights(p, a) == (False, expected)
    assert lights(p, p.plan(Mode.AVOID, 'BLOCKED', offset=shift, hazards=True)) == (True, 0)
    assert lights(p, p.plan(Mode.EMERGENCY_BRAKE, 'BRAKE', offset=shift,
                            emergency=True)) == (False, 0)


def test_camera_failure_and_pedestrian_with_rear_vehicle():
    p = Planner(straight(), 30)
    a = step(p, camera=3)
    assert a.reason == 'CAMERA_FAILED_PULL_OVER' and lights(p, a) == (True, 0)
    p = Planner(straight(), 30)
    a = step(p, objects=[obstacle(6., kind=2), obstacle(-10., track=2)])
    assert a.emergency and a.horn and lights(p, a) == (True, 0)


def approach():
    p = Planner(straight(length=200, shoulder=2.635), 50)
    v = 50/3.6
    for i in range(3):
        t = .05*i
        a = step(p, t, x=5.+v*t, speed=v, objects=[obstacle(70.-(v+10.)*t, vx=-10.)])
    assert a.reason == 'ONCOMING_AVOID' and lights(p, a) == (True, 0)
    assert p.shift.high_speed_entry
    mid = p.shift.start+12.
    a = step(p, 1.2, x=mid, y=-p.shift(mid), speed=10., objects=[obstacle(42., vx=-10.)])
    assert a.reason == 'ONCOMING_AVOID' and lights(p, a) == (True, 0)
    return p


def test_high_speed_stop_pass_return_and_alignment():
    p = approach()
    x = p.shift.end+4.
    d = p.shift.distance
    for i in range(10):
        v = (4., 1., .1, .06)[i] if i < 4 else 0.
        car = obstacle(-1.-.5*i, d, vx=-10.)
        a = step(p, 3.+.05*i, x=x, y=-d, speed=v, objects=[car])
        if i < 9:
            assert a.reason == 'WAIT_PASS' and a.speed == 0.
            assert lights(p, a) == (True, 0)
    assert p.passed and a.reason == 'RETURN_PREP'
    for i in range(60):
        assert not a.speed and not p.returning and p.shift.back is None
        assert a.reason == ('RETURN_PREP' if i < 20 else 'RETURN_SIGNAL')
        assert lights(p, a) == (False, int(i >= 20))
        a = step(p, 3.5+.05*i, x=x, y=-d, speed=0.)
    assert a.reason == 'RETURN_LANE' and a.speed > 0. and lights(p, a) == (False, 1)
    end = p.shift.back+p.shift.back_length
    for t, lateral, deg, signal in [(7., .41, 0., 1), (7.05, .2, 6., 1), (7.1, .2, 3., 0)]:
        p.on_pose(Pose(t, end, -lateral, math.radians(deg), 3.))
        p.on_perception(perception(t))
        assert lights(p, p.step(t)) == (False, signal)
    assert p.shift is None and not p.returning


def test_car_already_passed_does_not_allow_rolling_return():
    p = approach()
    x, d = p.shift.end+4., p.shift.distance
    for i in range(12):
        car = obstacle(-8., d, vx=-9.)
        v = 3. if not i else .06 if i < 7 else 0.
        a = step(p, 3.+.05*i, x=x, y=-d, speed=v, objects=[car])
        assert p.passed
        if i < 11:
            assert a.reason == 'WAIT_PASS' and lights(p, a) == (True, 0)
    assert a.reason == 'RETURN_PREP' and not a.speed
    for i in range(21):
        a = step(p, 3.6+i*.05, x=x, y=-d, speed=0.)
    assert lights(p, a) == (False, 1)
    a = step(p, 4.65, x=x, y=-d, speed=.1, objects=[obstacle(2., kind=2)])
    assert a.emergency and lights(p, a) == (True, 0)


def ready_to_return(seconds=2.):
    p = Planner(straight(length=200), 30, return_signal_s=seconds)
    p.shift, p.goal = Shift(10., 24., 2.65), 29.8
    p.track, p.oncoming_since = 20, -3.
    for i in range(-5, 0):
        assert stopped_tick(p, i).reason == 'WAIT_PASS'
    p.passed = True
    return p


def stopped_tick(p, i, objects=(), speed=0.):
    return step(p, i*.05, x=29., y=-2.65, speed=speed, objects=objects)


@pytest.mark.parametrize('seconds,ticks', [(2., 40), (.75, 15)])
def test_stationary_signal_duration(seconds, ticks):
    p = ready_to_return(seconds)
    for i in range(20+ticks):
        a = stopped_tick(p, i)
        assert not a.speed and not p.returning and p.shift.back is None
        assert lights(p, a) == (False, int(i >= 20))
        assert all(y == pytest.approx(-2.65) for x, y, _ in a.path if x >= 29.)
    a = stopped_tick(p, 20+ticks)
    assert a.reason == 'RETURN_LANE' and a.speed > 0. and lights(p, a) == (False, 1)


@pytest.mark.parametrize('seconds', [0., -1., math.nan, 10.5, True])
def test_invalid_return_signal_setting(seconds):
    with pytest.raises(ValueError):
        Planner(straight(), 30, return_signal_s=seconds)


@pytest.mark.parametrize('direction', ['rear', 'oncoming'])
def test_approaching_vehicle_at_departure_restarts_signal(direction):
    p = ready_to_return()
    for i in range(60):
        a = stopped_tick(p, i)
    assert lights(p, a) == (False, 1) and not a.speed
    # 출발 틱부터 0.6초간 접근한다. 뒤차는 두 번째 관측부터 실패로 센다.
    for i in range(13):
        x, v = (-24.+.5*i, 10.) if direction == 'rear' else (32.-.5*i, -10.)
        a = stopped_tick(p, 60+i, [obstacle(x, 2.65, vx=v, track=32)])
        assert not a.speed and not p.returning
        if i <= (11 if direction == 'rear' else 10):
            assert a.reason == 'RETURN_SIGNAL' and lights(p, a) == (False, 1)
        else:
            assert a.reason == 'WAIT_PASS' and lights(p, a) == (True, 0)
    passed_x = 30. if direction == 'rear' else -8.
    for i in range(60):
        a = stopped_tick(p, 73+i, [obstacle(passed_x+v*.05*i, 2.65, vx=v, track=32)])
        assert not a.speed and lights(p, a) == (False, int(i >= 20))
    assert stopped_tick(p, 133).reason == 'RETURN_LANE'


def test_brief_creep_requires_fresh_stop_but_keeps_signal():
    p = ready_to_return()
    for i in range(60):
        a = stopped_tick(p, i)
    assert lights(p, a) == (False, 1)
    for i in range(60, 65):
        a = stopped_tick(p, i, speed=.06 if i == 60 else 0.)
        assert not a.speed and lights(p, a) == (False, 1)
    assert stopped_tick(p, 65).reason == 'RETURN_LANE'


def test_brake_during_left_signal_preserves_full_visible_wait():
    p = ready_to_return()
    for i in range(40):
        a = stopped_tick(p, i)
    assert lights(p, a) == (False, 1)
    a = stopped_tick(p, 40, [obstacle(2., kind=2)])
    assert a.emergency and lights(p, a) == (True, 0)
    for i in range(41, 160):
        a = stopped_tick(p, i)
        assert not a.speed
        assert lights(p, a) == (i < 100, int(i >= 120))
    assert stopped_tick(p, 160).reason == 'RETURN_LANE'


def rear_car(track=32, vx=10.):
    return obstacle(-24., 2.65, vx=vx, track=track)


@pytest.mark.parametrize('tick', [8, 20, 33, 60])
def test_one_confirmed_rear_tick_keeps_stage_and_stops(tick):
    p = ready_to_return()
    for i in range(tick-1):
        stopped_tick(p, i)
    before = stopped_tick(p, tick-1, [rear_car()])
    assert p.return_failed_since is None
    held = stopped_tick(p, tick, [rear_car()])
    assert p.return_failed_since == pytest.approx(tick*.05)
    assert held.reason == before.reason and lights(p, held) == lights(p, before)
    assert not held.speed and not p.returning and p.shift.back is None
    # 준비 마지막에 막혔다면 실제 왼쪽 점등은 검사를 통과한 다음 틱부터다.
    launch = 61 if tick in (20, 60) else 60
    for i in range(tick+1, launch):
        a = stopped_tick(p, i)
        assert not a.speed and not a.hazards and a.turn_signal == int(i >= 20)
        assert p.return_failed_since is None
    assert stopped_tick(p, launch).reason == 'RETURN_LANE'


def test_changed_id_and_reused_scan_are_not_two_rear_observations():
    p = ready_to_return()
    for i in range(27):
        stopped_tick(p, i)
    # 번호 변경, 한 스캔 재사용, 관측 누락, 속도 부호 변경은 연속 확인이 아니다.
    for i, cars in [(27, [rear_car(31, -12.)]), (28, [rear_car(32)]),
                    (29, [rear_car(33)]), (30, None), (31, []),
                    (32, [rear_car(33)]), (33, [rear_car(33, -12.)]),
                    (34, [rear_car(33)])]:
        if cars is None:
            p.on_pose(Pose(i*.05, 29., -2.65, 0., 0.))
            a = p.step(i*.05)
        else:
            a = stopped_tick(p, i, cars)
        assert p.return_failed_since is None
        assert a.reason == 'RETURN_SIGNAL' and lights(p, a) == (False, 1)
    a = stopped_tick(p, 35, [rear_car(33)])
    assert p.return_failed_since == pytest.approx(1.75) and not a.speed


@pytest.mark.parametrize('car', [obstacle(9., 2.65), obstacle(35., 2.65, vx=-9.), rear_car()])
def test_transient_block_on_launch_tick_waits_for_clear_scan(car):
    p = ready_to_return()
    for i in range(60):
        stopped_tick(p, i)
    a = stopped_tick(p, 60, [car])
    assert a.reason == 'RETURN_SIGNAL' and lights(p, a) == (False, 1)
    assert not p.returning and not a.speed
    assert stopped_tick(p, 61).reason == 'RETURN_LANE'


def test_independent_blocks_do_not_accumulate_and_lidar_failure_takes_priority():
    p = ready_to_return()
    for i in range(60):
        blocked = 25 <= i < 33 or 40 <= i < 48
        a = stopped_tick(p, i, [obstacle(9., 2.65)] if blocked else [])
        if i >= 20:
            assert a.reason == 'RETURN_SIGNAL' and not a.speed and not a.hazards
    a = step(p, 3., x=29., y=-2.65, speed=0., lidar=3)
    assert a.reason == 'LIDAR_UNAVAILABLE' and lights(p, a) == (True, 0)
    assert p.return_ready_since is p.return_signal_since is p.return_failed_since is None
