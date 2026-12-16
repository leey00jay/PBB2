"""정지 요청이 뒤늦게 온 경우와 브리지 적용 지연을 포함한 직선 모형."""
from collections import deque
import math

import pytest

from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from samples import inputs


def stop_trial(distance, delay, drag):
    pi = SpeedPI()
    x = v = 0.
    pending = deque([(0., 0.)]*delay)
    for i in range(460):
        t = i*.05
        plan, odom = inputs(t, v, x, target=30/3.6)
        if i == 260:
            line = x+distance
            arrival_speed = v
        if i >= 260:
            plan.mode = plan.STOP
            plan.stop_target_valid = True
            plan.stop_target.x = line
            plan.target_speed_mps = min(30/3.6, math.sqrt(3*max(0., line-x-3.2)))
        pending.append(compute_control(plan, odom, t, t, t, t, speed_controller=pi)[:2])
        gas, brake = pending.popleft()
        assert gas*brake == 0
        v = max(0., v+.05*(4*gas-8*brake-drag*v))
        x += v*.05
    assert abs(arrival_speed-30/3.6) < .25
    assert v == 0
    return line-x


@pytest.mark.parametrize('distance', [14., 30.])
@pytest.mark.parametrize('delay', [0, 2, 4])
@pytest.mark.parametrize('drag', [.03, .10, .15])
def test_front_bumper_stays_before_line(distance, delay, drag):
    assert 2.45 < stop_trial(distance, delay, drag) < 4.


if __name__ == '__main__':
    for d in (14., 30.):
        gaps = [stop_trial(d, delay, drag) for delay in (0, 2, 4) for drag in (.03, .10, .15)]
        print(d, 'min %.3f max %.3f overshoot %d / %d' %
              (min(gaps), max(gaps), sum(gap < 2.45 for gap in gaps), len(gaps)))


def test_late_stop_keeps_steering_and_plan_signals():
    from pbb_control.core import command_flags
    plan, odom = inputs(speed=8., target=8., path=[(i, .3) for i in range(-2, 38)])
    plan.mode = plan.STOP
    plan.stop_target_valid = plan.horn = True
    plan.stop_target.x = 14.
    gas, brake, steer, reason = compute_control(
        plan, odom, 10., 10., 10., 10., speed_controller=SpeedPI())
    assert gas == 0 and brake == pytest.approx(64/(2*10.8*6))
    assert steer < 0 and reason == 'stop_braking'
    assert command_flags(plan, reason) == (False, False, True)
    plan.emergency_stop = True
    assert compute_control(plan, odom, 10., 10., 10., 10.)[:3] == (0., 1., 0.)
