"""실제 S2 재시험에서 본 페달 해제와 선회 중 뒤축 옆밀림 회귀 시험."""
import math

import pytest

from ice_trial import CONFIG, L, GRIP, trial
from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from pbb_control.slip import SlipControl
from samples import inputs, Obj, stamp


def turn(tick, slip, pi, *, sign=1, stop=False, emergency=False, target=30/3.6, vy=.09):
    t = 10.+tick*.05
    path = [(i, sign*.012*(i+L/2)**2) for i in range(-2, 35)]
    plan, odom = inputs(t, speed=8.4, path=path, target=target)
    plan.emergency_stop = emergency
    if stop:
        plan.mode = plan.STOP
        plan.stop_target_valid = True
        plan.stop_target.x = 25.
    imu = Obj(header=Obj(stamp=stamp(t), frame_id='base_link'), angular_velocity=Obj(z=sign*.2))
    odom.twist.twist.linear.y = sign*vy
    d = {}
    command = compute_control(plan, odom, t, t, t, t, speed_controller=pi, slip=slip,
                              imu=imu, imu_received=t, details=d)
    return command, d


def cruising():
    pi = SpeedPI()
    pi.integral = .44/pi.ki
    return SlipControl(**CONFIG['slip']), pi


@pytest.mark.parametrize('sign', [-1, 1])
def test_fast_turn_rear_velocity_and_bumpless_recovery(sign):
    slip, pi = cruising()
    previous, log = turn(0, slip, pi, sign=sign)
    assert log['slip_state'] == 'NORMAL'
    command, log = turn(1, slip, pi, sign=sign)
    assert log['rear_slip'] and abs(log['rear_beta_rad']) < slip.rear_enter
    assert log['rear_vy_mps'] == pytest.approx(sign*(.09-L*.1))
    assert command[3] == 'slip_comp' and .34 < command[0] < previous[0] and command[1] == 0
    ref = log['slip_reference_mps']
    for tick in range(2, 11):
        previous = command
        command, log = turn(tick, slip, pi, sign=sign, vy=.2)
        if log['slip_state'] == 'RECOVER':
            break
        assert command[1] == 0 and 0 < command[0] <= .445
        expected = slip.decel_mps2*(.6+.4*(math.hypot(8.4, .2)-7.5))*.05
        assert ref-log['slip_reference_mps'] == pytest.approx(expected)
        ref = log['slip_reference_mps']
    assert log['slip_state'] == 'RECOVER' and pi.slip_reference is None
    assert abs(command[0]-previous[0]) < .05


@pytest.mark.parametrize('case', ['stop', 'emergency', 'expired', 'slow', 'zero'])
def test_no_pedal_floor_overrides_stop_or_slow_command(case):
    slip, pi = cruising()
    for tick in (0, 1):
        command, log = turn(tick, slip, pi)
    assert command[0] > 0 and log['slip_state'] == 'SLIP'
    if case == 'expired':
        pi.previous_time -= .3
    command, log = turn(2, slip, pi, stop=case=='stop', emergency=case=='emergency',
                        target={'slow':2., 'zero':0.}.get(case, 30/3.6))
    assert command[0] == 0 and pi.slip_reference is None
    if case in ('emergency', 'zero'):
        assert command[:3] == (0., 1., 0.)
    if case == 'stop':
        assert command[1] == 0.


def test_disabled_and_prior_braking():
    slip, pi = cruising()
    slip.enabled = False
    _, baseline = cruising()
    for tick in range(8):
        command, log = turn(tick, slip, pi)
        assert command == turn(tick, None, baseline)[0]
    assert log['rear_slip'] and pi.slip_reference is None
    pi.last_output = (0., .1)
    assert pi.slip_step(8., 10.4, .5, .44) is None


@pytest.mark.parametrize('entry', [
    (212.12, 106.649, 40.580, 1.9478, 8.342675, .012276, .199009),
    (211.93, 106.725, 40.411, 1.9440, 8.341221, .012210, .198252)])
@pytest.mark.parametrize('friction,settings', [(.18, {'decel_mps2': .5}), (.19, {})])
def test_recorded_entry_v2(entry, friction, settings):
    # v2 끔/켬의 진입 상태만 복사했다. 그 뒤의 차량 운동은 모형으로 계산한다.
    def run(enabled, **override):
        slip = SlipControl(enabled, **{**CONFIG['slip'], **settings, **override})
        return trial(slip, GRIP[friction], cruise=True, entry=entry, initial_drive=1.37, initial_gas=.445)

    off = run(False)
    old = run(True, rear_speed_enter=1., decel_mps2=0.)
    new = run(True)
    assert max(r['distance'] for r in off) > 1.
    assert max(r['heading'] for r in old) >= 30 and old[-1]['reason'] == 'path_too_far'
    assert new[-1]['s'] >= 266 and new[-1]['slip_state'] == 'NORMAL'
    assert max(r['distance'] for r in new) <= 1. and max(r['heading'] for r in new) < 30
    active = [r for r in new if r['slip_state'] == 'SLIP']
    assert active and all(0 < r['gas'] < .46 and r['brake'] == 0. for r in active)
    assert all(a['gas']*a['brake'] == 0 for a in new)
