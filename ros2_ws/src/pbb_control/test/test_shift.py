"""변속 구간의 페달과 시간차가 있는 조향·회전 측정 회귀 시험."""
import math

import pytest

from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from pbb_control.slip import SlipControl
from samples import inputs


@pytest.mark.parametrize('kmh', [15.99, 16., 16.01, 30.])
@pytest.mark.parametrize('use_pi', [False, True])
def test_shift_speed_boundary(kmh, use_pi):
    plan, odom = inputs(speed=kmh/3.6, target=1.)
    pi = SpeedPI() if use_pi else None
    gas, brake, _, reason = compute_control(plan, odom, 10., 10., 10., 10., speed_controller=pi)
    assert reason == 'tracking_slowdown' and gas == 0
    assert (brake > 0) == (kmh < 16.)
    if use_pi and kmh >= 16.:
        assert pi.integral == 0 and pi.last_output == (0., 0.)


@pytest.mark.parametrize('required', [2., 2.5, 2.51, 7.])
@pytest.mark.parametrize('slipping', [False, True])
def test_short_stop_logs_risk_even_in_slip(required, slipping):
    plan, odom = inputs(speed=5., target=4.)
    plan.mode = plan.AVOID
    plan.stop_target_valid = True
    plan.stop_target.x = .8+25/(2*required)
    slip = SlipControl()
    if slipping:
        slip.state = 'SLIP'
    details = {}
    gas, brake, _, reason = compute_control(plan, odom, 10., 10., 10., 10., slip=slip,
                                            speed_controller=SpeedPI(), details=details)
    assert gas == 0 and details['required_decel_mps2'] == pytest.approx(required)
    if required <= 2.5:
        assert brake == 0 and not details.get('brake_lock_risk')
    else:
        assert brake == pytest.approx(min(1., required/6))
        assert details['brake_lock_risk'] and reason == 'stop_braking'


def test_hold_emergency_and_low_speed_braking():
    plan, odom = inputs(speed=6., target=0.)
    details = {}
    assert compute_control(plan, odom, 10., 10., 10., 10., details=details)[:3] == (0., 1., 0.)
    assert details['brake_lock_risk']
    plan.emergency_stop = True
    assert compute_control(plan, odom, 10., 10., 10., 10.) == (0., 1., 0., 'planning_emergency_stop')
    plan, odom = inputs(speed=.8, target=1.)
    plan.stop_target_valid = True
    plan.stop_target.x = .9
    gas, brake, _, reason = compute_control(plan, odom, 10., 10., 10., 10.)
    assert gas == 0 and brake == 1 and reason == 'at_stop_target'
    plan, odom = inputs(speed=4., target=2.)
    slip = SlipControl(coast=False)
    slip.state = 'SLIP'
    assert compute_control(plan, odom, 10., 10., 10., 10., slip=slip)[:2] == (0., .06)


def detect(slip, i, r, ref=0., beta=0., v=5., rear=None):
    now = 10.+.05*i
    details = {}
    slip.update(now, v, beta, r, ref, math.atan(ref*3./v), 8., details, .5,
                sample_times=(now-.05, now-.05), wheelbase=3.,
                rear_vy=rear, rear_beta=None if rear is None else math.atan2(rear, v))
    return details


def test_only_sustained_same_signal_same_direction_counts():
    slip = SlipControl()
    for i in range(12):
        detect(slip, i, .061 if i % 2 else -.062, beta=.12*(-1)**i)
        assert slip.state == 'NORMAL'
    for i in range(12, 20):
        detect(slip, i, .1 if i % 2 else 0., beta=0. if i % 2 else .12)
        assert slip.state == 'NORMAL'
    for i in range(20, 24):
        detect(slip, i, -.1)
    assert slip.state == 'SLIP'
    for i in range(24, 34):
        detect(slip, i, .061 if i % 2 else -.062)
    assert slip.state == 'RECOVER'


@pytest.mark.parametrize('sign', [-1, 1])
def test_delayed_turn_and_real_yaw_residual(sign):
    slip = SlipControl()
    for i, r in enumerate([0., 0., 0., 0., .10, .17, .23]):
        log = detect(slip, i, sign*r, sign*.23 if i >= 2 else 0.)
        assert log['detection_ref_rad_s'] == pytest.approx(sign*.23 if i >= 4 else 0.)
        assert slip.state == 'NORMAL'
    for i in range(7, 11):
        detect(slip, i, sign*.35, sign*.23)
    assert slip.state == 'SLIP'


def test_rear_angle_increases_during_decelerating_turn():
    slip = SlipControl()
    for i, (v, vy) in enumerate([(5.055, .158), (3.710, .144)]):
        log = detect(slip, i, -.22, -.20, beta=-.05, v=v, rear=vy)
        assert log['rear_beta_rad'] > slip.rear_enter
        assert not log['rear_slip'] and slip.state == 'NORMAL'
    for i in (2, 3):
        log = detect(slip, i, -.22, -.20, beta=-.05, v=3.7, rear=.20)
    assert log['rear_slip'] and slip.state == 'SLIP'


def test_no_accumulation_or_pedal_pulse_at_coast_boundary():
    pi = SpeedPI()
    # 적분 갱신 전 +.00075, 갱신 후 -.00030인 경계에서도 두 페달을 놓는다.
    pi.integral = .062/pi.ki
    assert pi.step(2., 6., 10., allow_brake=False) == (0., 0.)
    for i in range(1, 21):
        assert pi.step(2., 6., 10.+i*.05, allow_brake=False) == (0., 0.)
    assert pi.integral == pytest.approx(.062/pi.ki)
    assert pi.step(2., 4., 11.05)[1] > 0
    assert pi.step(2., 5., 11.05, allow_brake=False) == (0., 0.)
