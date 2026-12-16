"""ROS 시각의 나노초 반올림과 실제 표본 누락을 구분한다."""
import math

import pytest

from pbb_control.core import HazardHold, compute_control, freshness
from pbb_control.longitudinal import SpeedPI
from pbb_control.slip import SlipControl
from samples import Obj, inputs, stamp


def rear(slip, now, odom, imu):
    log = {}
    slip.update(now, 8., .01, .2, .2, .07, 8., log, .5,
                rear_beta=-.04, rear_vy=-.32, sample_times=(odom, imu))
    return log['rear_slip']


@pytest.mark.parametrize('gap,elapsed,expected', [
    (.050000001, .049999999, True),
    (.050000001, .05, True),
    (.05, .049999999, True),
    (.050002, .05, False),
    (.05, .049998, False),
    (.1, .05, False),
])
def test_rear_alignment_and_duration(gap, elapsed, expected):
    # 100초 부근에서 두 차를 float로 빼면 각각 기존 경계보다 조금 크고 작다.
    slip = SlipControl()
    assert not rear(slip, 100., 100.-gap, 100.)
    assert rear(slip, 100.+elapsed, 100.-gap+elapsed, 100.+elapsed) is expected


def test_reused_sample_is_not_another_tick():
    slip = SlipControl()
    assert not rear(slip, 100., 100., 100.)
    assert not rear(slip, 100.05, 100., 100.05)


def test_enter_exit_and_recover_at_rounded_boundaries():
    slip = SlipControl()

    def state(t, beta):
        slip.update(t, 6., beta, 0., 0., 0., 6., {}, .5)
        return slip.state

    assert state(100., .2) == 'NORMAL'
    assert state(100.149999999, .2) == 'SLIP'
    assert state(100.3, 0.) == 'SLIP'  # 0.150000001초 간격
    for i in range(1, 7):
        assert state(100.3+i*.05, 0.) == 'SLIP'
    assert state(100.649999999, 0.) == 'RECOVER'
    for i in range(1, 16):
        assert state(100.65+i*.05, 0.) == 'RECOVER'
    assert state(101.449999998, 0.) == 'NORMAL'


@pytest.mark.parametrize('odom_age,imu_age,usable', [
    (.100000002, 0., True), (.100002, 0., False),
    (0., -.050000001, True), (0., -.050002, False),
    (.1, .149999999, False), (.1, .149998, True),
])
def test_imu_sample_window(odom_age, imu_age, usable):
    plan, odom = inputs(100., speed=5.)
    odom.header.stamp = stamp(100.-odom_age)
    imu = Obj(header=Obj(stamp=stamp(100.-imu_age), frame_id='base_link'),
              angular_velocity=Obj(z=.1))
    details = {}
    compute_control(plan, odom, 100., 9., 9., 9., imu=imu, imu_received=9.,
                    slip=SlipControl(), details=details)
    assert (details['yaw_rate_rad_s'] is not None) is usable


@pytest.mark.parametrize('age,expected', [
    (-.100000001, ''), (-.100002, 'future_stamp'),
    (.299999999, 'expired'), (.299998, ''),
])
def test_plan_and_odometry_exclusive_expiry(age, expected):
    plan, odom = inputs(100.)
    odom.header.stamp = stamp(100.-age)
    assert freshness(odom.header, plan.valid_for, 100., 3., 3.) == expected
    reason = compute_control(plan, odom, 100., 3., 3., 3.)[3]
    assert reason == ('odometry_expired' if expected else 'tracking')


@pytest.mark.parametrize('extra,valid', [(1e-9, True), (2e-6, False)])
def test_pi_gap(extra, valid):
    pi = SpeedPI()
    pi.integral = .44/pi.ki
    pi.step(8., 8., 100.)
    assert (pi.slip_step(8., 100.15+extra, .2, .44) is not None) is valid
    pi.step(8., 8., 100.45+2*extra)
    assert (pi.integral > 0) is valid


def test_one_second_deadlines():
    pi = SpeedPI()
    pi.step(6.9, 7., 100., allow_brake=False, shift_floor=.15)
    for i in range(1, 20):
        assert pi.step(6.9, 7., 100.+.05*i, allow_brake=False, shift_floor=.15) == (.15, 0.)
    assert pi.step(6.9, 7., 100.999999999, allow_brake=False, shift_floor=.15) == (0., 0.)
    lights = HazardHold()
    lights.apply(Obj(hazard_lights=True), 0)
    lights.apply(Obj(hazard_lights=False), 50_000_000)
    cmd = Obj(hazard_lights=False)
    lights.apply(cmd, 1_049_999_999)
    assert not cmd.hazard_lights


def test_delayed_imu_uses_only_commands_strictly_before_sample():
    slip = SlipControl()
    for now, imu, angle in [(10., 10., .02), (10.05, 10.05, .05),
                            (10.1, 10.050000002, .08)]:
        log = {}
        slip.update(now, 6., 0., 0., .1, angle, 6., log, .5,
                    sample_times=(now, imu), wheelbase=3.)
    # 표본과 사실상 같은 10.05초 명령을 제외하고 그 직전 명령을 사용한다.
    assert log['detection_ref_rad_s'] == pytest.approx(2.*math.tan(.02))
    slip.update(10.15, 6., 0., 0., .1, .08, 6., log, .5,
                sample_times=(10.15, 10.149999998), wheelbase=3.)
    assert log['detection_ref_rad_s'] == .1
