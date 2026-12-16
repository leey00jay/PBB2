"""뒤축 감지와 실제 감속에 맞춘 곡선 회귀 시험."""
import math

import pytest

from ice_trial import CONFIG, GRIP, L, SlipControl, braking, trial
from pbb_control.core import compute_control
from samples import Obj, inputs, stamp


def corner(slip, tick, sign=1, *, imu_age=0., odom_age=0., vy=-.02, stop=False, far=False):
    t = 10.+tick*.05
    path = [(i, sign*(4. if far else .011*(i+L/2)**2)) for i in range(-2, 35)]
    plan, odom = inputs(t, speed=6.1, path=path, target=8.)
    odom.twist.twist.linear.y = sign*vy
    odom.header.stamp = stamp(t-odom_age)
    imu = Obj(header=Obj(stamp=stamp(t-imu_age), frame_id='base_link'),
              angular_velocity=Obj(z=sign*.15))
    if stop:
        plan.mode = plan.STOP
        plan.stop_target_valid = True
        plan.stop_target.x = 25.
    details = {}
    result = compute_control(plan, odom, t, t, t, t, slip=slip, imu=imu,
                             imu_received=t-imu_age, details=details)
    return result, details


@pytest.mark.parametrize('sign', [-1, 1])
def test_outward_before_yaw_threshold(sign):
    slip = SlipControl(**CONFIG['slip'])
    assert corner(slip, 0, sign)[1]['slip_state'] == 'NORMAL'
    (gas, brake, steer, reason), d = corner(slip, 1, sign)
    assert abs(d['yaw_error_rad_s']) < slip.yaw_enter and abs(d['beta_rad']) < slip.beta_enter
    assert d['rear_beta_rad'] == pytest.approx(sign*math.atan2(-.02-L/2*.15, 6.1))
    assert d['rear_slip'] and d['slip_state'] == 'SLIP'
    assert gas == brake == 0. and reason == 'slip_comp'
    assert steer*sign < 0. and d['correction_rad']*d['yaw_error_rad_s'] < 0.
    assert corner(slip, 2, sign, stop=True)[0][:2] == (0., 0.)
    assert corner(slip, 3, sign, far=True)[0] == (0., 1., 0., 'path_too_far')
    assert corner(slip, 4, sign)[1]['slip_state'] == 'NORMAL'


@pytest.mark.parametrize('change', [dict(imu_age=.05), dict(odom_age=.05), dict(sign=-1),
                                    dict(imu_age=.1), dict(imu_age=.15), dict(vy=.19)])
def test_requires_new_aligned_samples_and_same_turn(change):
    slip = SlipControl()
    corner(slip, 0)
    assert corner(slip, 1, **change)[1]['slip_state'] == 'NORMAL'


def test_disabled_detects_without_changing_output():
    slip = SlipControl(False)
    for tick in range(4):
        result, d = corner(slip, tick)
        assert result == corner(None, tick)[0]
    assert d['rear_slip'] and d['slip_state'] == 'SLIP'


@pytest.mark.parametrize('box,decel,meters', [(.18, 1.47, 21.5), (.19, 1.54, 20.4),
                                               (.20, 1.64, 19.4), (.25, 2.02, 15.6)])
def test_ice_braking_distance(box, decel, meters):
    actual, distance = braking(GRIP[box])
    assert actual == pytest.approx(decel, abs=.02)
    assert distance == pytest.approx(meters, abs=.5)


@pytest.mark.parametrize('cruise', [False, True])
def test_mapped_curve_accelerating_and_cruising(cruise):
    dry = trial(SlipControl(**CONFIG['slip']), 1.33, cruise=cruise)
    assert dry[-1]['s'] >= 266 and all(r['slip_state'] == 'NORMAL' for r in dry)
    off, on = [trial(SlipControl(enabled, **CONFIG['slip']), GRIP[.18], cruise=cruise)
               for enabled in (False, True)]
    first = next(i for i, r in enumerate(on) if r['slip_state'] == 'SLIP')
    assert first > 0 and on[first]['rear_slip']
    assert all(a['speed'] == b['speed'] for a, b in zip(on[:first+1], off[:first+1]))
    # 이전 명령이 실제로 주행 중일 때만 페달을 유지한다. 적용 지연은 한 틱이다.
    assert .3 < on[first+1]['gas'] < .44 and on[first+1]['brake'] == 0.
    assert on[first]['slip_reference_mps'] < on[first]['speed']
    assert any(r['slip_state'] == 'RECOVER' for r in on) and on[-1]['slip_state'] == 'NORMAL'
    assert on[-1]['s'] >= 266 and max(r['heading'] for r in on) < 30
    peak = max(r['distance'] for r in on)
    assert peak <= 1. and peak < max(r['distance'] for r in off)
