"""계획의 방향 지시와 제어 자체 정지를 구분한다."""
import pytest

from pbb_control.core import HazardHold, command_flags, command_turn_signal, compute_control
from samples import Obj, Planning, inputs, stamp


def command(plan, reason):
    emergency, hazard, horn = command_flags(plan, reason)
    return Obj(emergency_stop=emergency, hazard_lights=hazard, horn=horn,
               turn_signal=command_turn_signal(plan, reason))


@pytest.mark.parametrize('signal', [Planning.TURN_LEFT, Planning.TURN_RIGHT, Planning.TURN_NONE])
@pytest.mark.parametrize('hazard', [False, True])
def test_pass_signal_independently_of_hazard(signal, hazard):
    plan, odom = inputs()
    plan.turn_signal, plan.hazard_lights = signal, hazard
    reason = compute_control(plan, odom, 10., 10., 10., 10.)[3]
    cmd = command(plan, reason)
    assert cmd.turn_signal == signal and cmd.hazard_lights == hazard


def test_signal_changes_while_hazards_are_held():
    hold = HazardHold()
    plan, _ = inputs()
    for ms, hazard, signal in [(0, True, 0), (50, False, 1), (100, False, 2), (150, False, 0)]:
        plan.hazard_lights, plan.turn_signal = hazard, signal
        cmd = command(plan, 'tracking')
        hold.apply(cmd, ms*1_000_000)
        assert cmd.hazard_lights and cmd.turn_signal == signal


@pytest.mark.parametrize('fault', ['planning_missing', 'planning_expired', 'planning_wall_timeout',
                                   'planning_invalid', 'odometry_missing_or_stale', 'path_too_far'])
def test_control_stop_clears_previous_signal(fault):
    plan, odom = inputs()
    plan.turn_signal = Planning.TURN_LEFT
    assert command(plan, 'tracking').turn_signal == Planning.TURN_LEFT
    received = 10.
    if fault == 'planning_missing':
        plan = None
    elif fault == 'planning_expired':
        plan.header.stamp = stamp(9.7)
    elif fault == 'planning_wall_timeout':
        received = 9.5
    elif fault == 'planning_invalid':
        plan.valid = False
    elif fault == 'odometry_missing_or_stale':
        odom = None
    elif fault == 'path_too_far':
        odom.pose.pose.position.y = 4.
    reason = compute_control(plan, odom, 10., received, 10., 10.)[3]
    assert reason == fault
    cmd = command(plan, reason)
    assert cmd.emergency_stop and cmd.hazard_lights and cmd.turn_signal == Planning.TURN_NONE


@pytest.mark.parametrize('reason', ['clock_stalled', 'planning_multiple_publishers'])
def test_watchdog_clears_signal(reason):
    plan, _ = inputs()
    plan.turn_signal = Planning.TURN_RIGHT
    assert command(plan, reason).turn_signal == Planning.TURN_NONE


def test_planner_requested_braking_preserves_signal():
    plan, odom = inputs()
    plan.emergency_stop = plan.hazard_lights = True
    plan.turn_signal = Planning.TURN_RIGHT
    reason = compute_control(plan, odom, 10., 10., 10., 10.)[3]
    assert reason == 'planning_emergency_stop'
    cmd = command(plan, reason)
    assert cmd.emergency_stop and cmd.hazard_lights and cmd.turn_signal == Planning.TURN_RIGHT
