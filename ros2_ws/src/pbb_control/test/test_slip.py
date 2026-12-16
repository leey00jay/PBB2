import math

import pytest

from bicycle import CONFIG, metrics, simulate
from pbb_control.core import command_flags, compute_control
from pbb_control.slip import SlipControl
from samples import inputs, Obj, stamp


def step(slip, tick, rate, vy=0., age=0., frame='base_link', emergency=False, speed=8.):
    t = 10. + tick*.05
    plan, odom = inputs(t, speed=speed, target=8.33)
    plan.emergency_stop = emergency
    odom.twist.twist.linear.y = vy
    imu = Obj(header=Obj(stamp=stamp(t-age), frame_id=frame), angular_velocity=Obj(z=rate))
    details = {}
    result = compute_control(plan, odom, t, t, t, t, slip=slip, imu=imu,
                             imu_received=t-age, details=details)
    return result, details


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('coast', [False, True])
def test_imu_sign_time_and_rate_limit(sign, coast):
    slip = SlipControl(coast=coast)
    for i in range(3):
        assert step(slip, i, sign*.3)[1]['slip_state'] == 'NORMAL'
    (gas, brake, steer, why), log = step(slip, 3, sign*.3)
    assert why == 'slip_comp' and gas == 0 and brake == 0.
    assert log['yaw_ref_rad_s'] == 0 and log['target_speed_mps'] < 8.
    assert log['correction_rad'] == pytest.approx(-sign*.08)
    assert log['wheel_angle_rad'] == pytest.approx(-sign*.45*.05)
    assert sign*steer > 0  # 왼쪽 회전 과다 -> 오른쪽 CARLA 양수
    assert command_flags(None, why) == (False, False, False)
    assert step(slip, 4, 0., emergency=True)[0] == (0., 1., 0., 'planning_emergency_stop')
    assert slip.state == 'NORMAL'


def test_transient_and_hysteresis():
    slip = SlipControl()
    for tick in range(12):
        assert step(slip, tick, .4 if tick % 3 else 0.)[1]['slip_state'] == 'NORMAL'
    for tick in range(12, 16):
        step(slip, tick, .2)
    for tick in range(16, 30):
        assert step(slip, tick, .05)[1]['slip_state'] == 'SLIP'
    for tick in range(30, 37):
        assert step(slip, tick, .01)[1]['slip_state'] == 'SLIP'
    assert step(slip, 37, .01)[0][-1] == 'slip_recover'
    assert step(slip, 38, .01)[1]['slip_state'] == 'RECOVER'
    for tick in range(39, 54):
        step(slip, tick, .01)
    assert slip.state == 'NORMAL'


@pytest.mark.parametrize('age,frame,rate', [(.15, 'base_link', .4), (0., 'imu', .4),
                                            (0., 'base_link', math.nan)])
def test_unusable_imu_and_lateral_slip(age, frame, rate):
    slip = SlipControl()
    for tick in range(8):
        _, log = step(slip, tick, rate, age=age, frame=frame)
        assert log['yaw_rate_rad_s'] is None and slip.state == 'NORMAL'
    for tick in range(8, 12):
        result, log = step(slip, tick, rate, vy=1.2, age=age, frame=frame)
    assert result[-1] == 'slip_comp' and log['correction_rad'] == 0
    assert step(slip, 18, .2)[1]['slip_state'] == 'NORMAL'


def test_disabled_preserves_baseline_and_still_detects():
    slip = SlipControl(False)
    for i in range(8):
        result, log = step(slip, i, -.5)
        assert result == step(None, i, -.5)[0]
    assert log['slip_state'] == 'SLIP'
    assert log['correction_rad'] == 0
    for i in range(8):
        assert step(slip, 30+i, .5, speed=1.)[1]['slip_state'] == 'NORMAL'


@pytest.mark.parametrize('case', ['curve', 'change'])
def test_dynamic_dry_and_ice(case):
    dry = simulate(case, .9, True)
    assert metrics(dry)[4] == 0
    assert metrics(dry) == metrics(simulate(case, .9, False))
    off = simulate(case, .10, False)
    on = simulate(case, .10, True)
    distance, error, recovery, heading, count = metrics(on)
    assert distance <= 1. and heading < 30. and math.isfinite(recovery)
    assert count and metrics(off)[4] and error > metrics(dry)[1]
    assert distance <= metrics(off)[0]
    assert any(row['slip_state'] == 'RECOVER' for row in on)
    assert on[-1]['slip_state'] == 'NORMAL'
    for before, after in zip(on, on[1:]):
        assert after['gas']*after['brake'] == 0.
        if after['slip_state'] == 'SLIP':
            assert after['gas'] == 0 and after['brake'] <= .15
            assert abs(before['angle']-after['angle']) <= CONFIG['slip']['rate_rad_s']*.05+1e-8
