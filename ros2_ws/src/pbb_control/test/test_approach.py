"""정지 목표 접근과 변속 중 가속 유지. 실제 지명이나 구간 정보는 사용하지 않는다."""
import math

import pytest

from approach_trial import simulate
from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from samples import Planning, inputs


def approach(pi, mode, v, remaining, now=10., **opts):
    plan, odom = inputs(now, v, target=8.)
    plan.mode = mode
    plan.stop_target_valid = True
    plan.stop_target.x = remaining+(3.2 if mode == plan.STOP else .8)
    return compute_control(plan, odom, now, now, now, now, speed_controller=pi, **opts)


@pytest.mark.parametrize('mode', [Planning.STOP, Planning.AVOID, Planning.MINIMAL_RISK_STOP,
                                  Planning.YIELD, Planning.CAUTIOUS, Planning.FOLLOW])
def test_approach_without_braking_and_no_restart(mode):
    pi = SpeedPI()
    for i, speed in enumerate([15.99, 12., 8., 4., 3.01]):
        v = speed/3.6
        d = v*v/(2*1.1)
        log = {}
        gas, brake, _, _ = approach(pi, mode, v, d, 10.+i*.05, details=log)
        assert brake == 0
        assert log['target_speed_mps'] == pytest.approx(v)
        if v < 3.:
            assert gas == 0
    assert approach(pi, mode, 3./3.6, .15, 10.25)[:2] == (0., 1.)
    for i, v in enumerate([0., .05, .01, .17, 0.]):
        assert approach(pi, mode, v, .49, 10.3+i*.05)[:2] == (0., 1.)
    # 먼 목표로 변경하면 출발 가능해야 한다.
    assert approach(pi, mode, 0., .6, 10.6)[0] > 0


@pytest.mark.parametrize('speed,goal,mode,distance', [
    (8.33, 8.33, 'STOP', 46.), (5.55, 4.17, 'AVOID', 18.),
    (8.33, 4.17, 'MINIMAL_RISK_STOP', 36.)])
@pytest.mark.parametrize('delay,drag', [(0, 1.1), (2, 1.1), (4, .9), (4, 1.3)])
def test_single_stop_under_low_speed_lock(speed, goal, mode, distance, delay, drag):
    pi = SpeedPI()
    pi.reference, pi.integral = speed, .44/pi.ki
    start = dict(stamp=10., speed_mps=speed, stop_remaining_m=distance, mode=mode)
    result = simulate(compute_control, pi, start, goal, (.44, 0.), {}, delay, drag, 20.)
    assert result['stopped'] and result['reroll'] == 0
    assert result['first_kmh'] <= 3. and result['mid'] == result['high'] == 0
    assert 0. <= result['error'] < .2


def test_shift_throttle_is_bounded_and_expires():
    pi = SpeedPI(max_throttle=.12)
    for i in range(45):
        t = 10.+.05*i
        plan, odom = inputs(t, 25/3.6, target=15/3.6)
        gas, brake, _, _ = compute_control(plan, odom, t, t, t, t, speed_controller=pi)
        assert brake == 0
        if i < 20:
            assert gas == .12
    assert gas == 0


def test_shift_does_not_override_emergency_or_late_request():
    pi = SpeedPI()
    plan, odom = inputs(10., 7., target=4.)
    assert compute_control(plan, odom, 10., 10., 10., 10., speed_controller=pi)[:2] == (.15, 0.)
    plan.emergency_stop = True
    assert compute_control(plan, odom, 10., 10., 10., 10., speed_controller=pi)[:3] == (0., 1., 0.)
    assert pi.shift_until == -math.inf
    assert approach(pi, Planning.STOP, 7., 3.)[:2] == (0., 1.)
    assert approach(pi, Planning.STOP, 2., .3)[:2] == (0., 1.)
