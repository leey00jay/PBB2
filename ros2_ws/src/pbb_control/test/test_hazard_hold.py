import pytest

from pbb_control.core import HazardHold, command_flags
from samples import Obj


def lights(hold, ms, requested=False, reason='tracking', horn=False):
    plan = Obj(hazard_lights=requested, horn=horn)
    emergency, hazard, sound = command_flags(plan, reason)
    command = Obj(emergency_stop=emergency, hazard_lights=hazard, horn=sound,
                  brake=float(emergency), throttle=0. if emergency else .3, steer=.1)
    original = vars(command).copy()
    hold.apply(command, ms*1_000_000)
    assert vars(command) == dict(original, hazard_lights=command.hazard_lights)
    assert plan.hazard_lights == requested
    return command.hazard_lights


def test_one_second_from_first_off_command():
    hold = HazardHold()
    assert not lights(hold, 0)
    assert lights(hold, 100, True, 'planning_emergency_stop', horn=True)
    assert lights(hold, 150)
    assert lights(hold, 1100)       # 요청 해제 후 0.95초
    assert not lights(hold, 1150)
    assert not lights(hold, 1200)   # 요청 해제 후 1.05초


def test_renewed_request_keeps_lights_on_until_next_release():
    hold = HazardHold()
    assert lights(hold, 0, True)
    assert lights(hold, 50)
    assert lights(hold, 950, True)
    assert lights(hold, 1050, True)
    assert lights(hold, 1100)
    assert lights(hold, 2050, horn=True)
    assert not lights(hold, 2100, horn=True)


@pytest.mark.parametrize('reason', ['planning_expired', 'clock_stalled', 'planning_multiple_publishers'])
def test_fault_release_uses_sim_time(reason):
    hold = HazardHold()
    assert lights(hold, 1000, reason=reason)
    assert lights(hold, 1000)
    assert lights(hold, 1000)
    assert lights(hold, 1950)
    assert not lights(hold, 2050)


def test_clock_rewind_and_other_controller_start_clear():
    hold = HazardHold()
    assert lights(hold, 3000, True)
    assert lights(hold, 3050)
    assert not lights(HazardHold(), 3100)
    assert not lights(hold, 0)
    assert lights(hold, 100, True)
    assert not lights(hold, 0)
