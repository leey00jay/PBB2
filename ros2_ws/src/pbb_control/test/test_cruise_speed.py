"""운영 설정으로 50 km/h 목표와 주행 중 정지 전환을 검사한다."""
import pytest

from bicycle import CONFIG
from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from samples import Planning, inputs


CRUISE = 50 / 3.6


def command(pi, plan, odom, t):
    return compute_control(plan, odom, t, t, t, t, speed_controller=pi,
                           max_speed=CONFIG['max_speed_mps'],
                           steering_curve=CONFIG['steering_curve_kmh'])


def test_configured_cruise_and_ceiling():
    pi = SpeedPI(CONFIG['max_throttle'])
    assert CONFIG['max_speed_mps'] == 14.
    for i, target in enumerate((CRUISE, 14., 14.001)):
        t = 10. + i*.05
        plan, odom = inputs(t, 45/3.6, target=target)
        gas, brake, steer, reason = command(pi, plan, odom, t)
        if target <= 14.:
            assert 0 < gas <= CONFIG['max_throttle']
            assert (brake, steer, reason) == (0., 0., 'tracking')
        else:
            assert (gas, brake, steer, reason) == (0., 1., 0., 'target_speed_out_of_range')


@pytest.mark.parametrize('mode, reason', [
    (Planning.EMERGENCY_BRAKE, 'planning_emergency_stop'),
    (Planning.MINIMAL_RISK_STOP, 'minimal_risk_stop'),
    (Planning.STOP, 'planning_stop'),
])
def test_full_brake_from_cruise_without_stop_point(mode, reason):
    pi = SpeedPI(CONFIG['max_throttle'])
    plan, odom = inputs(10., 49/3.6, target=CRUISE)
    assert command(pi, plan, odom, 10.)[0] > 0
    plan, odom = inputs(10.05, CRUISE, target=0.)
    plan.mode = mode
    assert command(pi, plan, odom, 10.05) == (0., 1., 0., reason)
    assert pi.reference is None


@pytest.mark.parametrize('remaining, reason', [(20., 'stop_braking'), (46., 'tracking_slowdown')])
def test_brake_from_cruise_with_stop_point(remaining, reason):
    plan, odom = inputs(10., CRUISE, target=CRUISE, path=[(0., 0.), (11., .3)])
    plan.mode = Planning.MINIMAL_RISK_STOP
    plan.stop_target_valid = True
    plan.stop_target.x = remaining + CONFIG['stop_point_margin_m']
    gas, brake, steer, actual = command(SpeedPI(), plan, odom, 10.)
    assert gas == 0. and steer < 0. and actual == reason
    expected = CRUISE**2 / (2 * remaining * 6.) if remaining == 20. else 0.
    assert brake == pytest.approx(expected)
