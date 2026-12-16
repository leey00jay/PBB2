"""기본 빙판에는 외력이 없으며, 별도 시험 설정을 넣을 때만 자차에 각충격량을 가한다."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from pbb_world.director import Director
from pbb_world.route_geometry import RouteTracker

CONFIG = Path(__file__).resolve().parents[4] / 'config'
SNAP = NS(timestamp=NS(delta_seconds=.05))


def scene(with_kick=True):
    d = Director.__new__(Director)
    d.ice = json.loads((CONFIG/'scenario.json').read_text())['S2_ice']
    if with_kick:
        d.ice['kick'] = dict(trigger_s=245., angular_impulse_nms=8000., duration_s=.15)
    d.tr = RouteTracker(json.loads((CONFIG/'route.json').read_text())['points'])
    d.carla, d.ego, d.actors = NS(Vector3D=NS), Mock(id=17), [Mock(), Mock()]
    d._log, d.ice_inside, d.kick_started = Mock(), True, None
    return d


def test_kick_once_on_ego_and_events():
    d = scene()
    cfg = d.ice['kick']
    start = cfg['trigger_s']
    d._ice_kick(0., start-.1, 8., SNAP)
    d._ice_kick(.05, start, 0., SNAP)
    d.ice_inside = False
    d._ice_kick(.1, start, 8., SNAP)
    d.ego.add_angular_impulse.assert_not_called()
    d.ice_inside = True
    for i in range(20):
        d._ice_kick(1.+i*.05, start+.1, 8., SNAP)
    kicks = [c.args[0].z for c in d.ego.add_angular_impulse.call_args_list]
    assert len(kicks) == math.ceil(cfg['duration_s']/.05)
    assert all(z < 0 for z in kicks)  # 지도 왼쪽 굽이에서 CARLA yaw는 음수
    assert math.radians(sum(kicks))/10000 == pytest.approx(-cfg['angular_impulse_nms'])
    for actor in d.actors:
        assert actor.mock_calls == []
    d.ego.apply_physics_control.assert_not_called()
    begin, end = d._log.call_args_list
    assert begin.args == ('ice_kick_start',) and begin.kwargs['actor_id'] == 17
    assert end.args == ('ice_kick_end',) and end.kwargs['elapsed_s'] == cfg['duration_s']
    assert end.kwargs['applied_z_nms'] == -cfg['angular_impulse_nms']


def test_kick_opposite_curve_partial_tick_and_exit():
    d = scene()
    d.ice['kick'].update(trigger_s=232., angular_impulse_nms=120., duration_s=.12)
    d.tr = NS(point_at=lambda s: (0, 0, -s*.02))
    for i in range(4):
        d._ice_kick(i*.05, 232., 8., SNAP)
    pieces = [math.radians(c.args[0].z)/10000 for c in d.ego.add_angular_impulse.call_args_list]
    assert pieces == pytest.approx([50., 50., 20.])
    d = scene()
    d._ice_kick(0., 245., 8., SNAP)
    d.ice_inside = False
    d._ice_kick(.05, 245.4, 8., SNAP)
    d.ice_inside = True
    d._ice_kick(.1, 245.8, 8., SNAP)
    assert d.ego.add_angular_impulse.call_count == 1
    assert d._log.call_args.args == ('ice_kick_end',)


def test_default_ice_has_no_impulse_or_kick_events():
    d = scene(with_kick=False)
    assert 'kick' not in d.ice and d.ice['friction'] == 0.19
    for i in range(110):
        s = 212. + 0.4 * i
        d.ice_inside = d.ice['s_start'] <= s <= d.ice['s_end']
        d._ice_kick(i * .05, s, 8., SNAP)
    assert d.ego.mock_calls == []
    assert d.kick_started is None
    d._log.assert_not_called()
