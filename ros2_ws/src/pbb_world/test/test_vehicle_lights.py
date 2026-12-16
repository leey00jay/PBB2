"""오프라인에서 제어 메시지, 헤드램프·방향 비트와 실제 HUD 픽셀을 대조한다."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from pbb_world.sync_log import SyncLog
from pbb_world.vehicle_lights import VehicleLamps

carla = pytest.importorskip('carla')
L = carla.VehicleLightState


@pytest.mark.parametrize('signal,expected', [(0, 0), (1, L.LeftBlinker), (2, L.RightBlinker), (3, 0)])
@pytest.mark.parametrize('hazard', [False, True])
def test_ego_lights_priority(signal, expected, hazard):
    from pbb_world.bridge import Control, ego_lights
    cmd = Control(turn_signal=signal, hazard_lights=hazard)
    if hazard:
        expected = L.LeftBlinker | L.RightBlinker
    assert ego_lights(L, False, 0., hazard, cmd.turn_signal) == L.Position | expected
    assert ego_lights(L, True, .6, hazard, cmd.turn_signal) == L.Position | L.LowBeam | L.Brake | expected


def test_hud_signal_and_hazard():
    from pbb_world.hud import Control, draw_signal

    def render(signal, hazard=False, bright=True):
        image = np.zeros((540, 960, 3), np.uint8)
        draw_signal(image, Control(turn_signal=signal, hazard_lights=hazard), bright)
        return image[475:, :180]

    assert not render(Control.TURN_NONE).any()
    left, right = render(Control.TURN_LEFT), render(Control.TURN_RIGHT)
    assert left[:, :64].sum() > left[:, 64:].sum()
    assert right[:, :64].sum() < right[:, 64:].sum()
    assert 0 < render(Control.TURN_LEFT, bright=False).sum() < left.sum()
    hazard = render(Control.TURN_RIGHT, True)
    assert np.array_equal(hazard, render(Control.TURN_LEFT, True))
    assert np.any(np.all(hazard == (0, 165, 255), axis=2))


def test_light_request_changes_only_and_group_readback():
    lamps = VehicleLamps(carla)
    actor = Mock(id=42)
    day, night = {'sun_altitude_angle': 40.}, {'sun_altitude_angle': -20.}
    lamps.apply(actor, None, day, 0.)
    lamps.apply(actor, None, day, 0.)
    actor.set_light_state.assert_called_once_with(L.NONE)
    lamps.apply(actor, True, night, .4)
    mask = L.LowBeam | L.Position | L.Brake | L.RightBlinker
    actor.set_light_state.assert_called_with(L(mask))
    d = NS(b=NS(last_lights=L.LeftBlinker, sync_log=SyncLog(None)),
           ego=NS(id=7), ticks=9, world=Mock(), _log=Mock())
    d.world.get_vehicles_light_states.return_value = {42: L(mask), 7: L.NONE}
    assert lamps.sample(d) is None
    d.ticks = 10
    assert lamps.sample(d) == {42: [mask, mask], 7: [L.LeftBlinker, 0]}
    d.world.get_vehicles_light_states.return_value = {42: L.NONE}
    assert lamps.sample(d)[42] == [mask, 0]
    actor.set_light_state.reset_mock()
    lamps.apply(actor, True, night, .4)
    actor.set_light_state.assert_called_once_with(L(mask))
    d.world.get_vehicles_light_states.side_effect = RuntimeError('readback')
    assert lamps.sample(d) is None
    assert lamps.sample(d) is None
    assert d.world.get_vehicles_light_states.call_count == 3
