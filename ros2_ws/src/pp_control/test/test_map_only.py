"""Server ownership and empty-world handoff checks; these do not run CARLA."""
from types import SimpleNamespace
from unittest.mock import Mock
import signal
import subprocess

import pytest

from pp_control import map_only


def world_fixture():
    world = Mock(spec=['get_settings', 'apply_settings', 'set_weather', 'get_actors', 'get_map'])
    settings = SimpleNamespace(synchronous_mode=True, fixed_delta_seconds=0.05, no_rendering_mode=True)
    world.get_settings.return_value = settings
    world.get_map.return_value.name = '/Game/Carla/Maps/Town10HD'
    world.get_actors.return_value.filter.return_value = []
    client = Mock(spec=['set_timeout', 'load_world'])
    client.load_world.return_value = world
    carla = SimpleNamespace(WeatherParameters=SimpleNamespace(ClearNoon=object()))
    return client, carla, world, settings


def test_empty_map_handoff_without_spawn_tick_or_driving_api():
    client, carla, world, settings = world_fixture()
    result = map_only.prepare_world(client, carla, 'Town10HD')
    assert result['initial_actor_counts'] == {'vehicles': 0, 'sensors': 0, 'walkers': 0}
    assert settings.synchronous_mode is False
    assert settings.fixed_delta_seconds is None
    assert settings.no_rendering_mode is False
    assert result['map'].endswith('/Town10HD')
    # spec above deliberately has no spawn_actor, tick, or control API.


def test_unexpected_actors_are_reported_without_destroying_them():
    client, carla, world, _ = world_fixture()
    actor = Mock()
    world.get_actors.return_value.filter.side_effect = lambda pattern: [actor] if pattern == 'vehicle.*' else []
    with pytest.raises(RuntimeError, match='액터'):
        map_only.prepare_world(client, carla, 'Town10HD')
    actor.destroy.assert_not_called()


def test_busy_port_does_not_start_or_signal_a_process(monkeypatch):
    sock = Mock()
    sock.bind.side_effect = OSError('Address already in use')
    context = Mock()
    context.__enter__ = Mock(return_value=sock)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(map_only.socket, 'socket', Mock(return_value=context))
    start, kill = Mock(), Mock()
    monkeypatch.setattr(map_only.subprocess, 'Popen', start)
    monkeypatch.setattr(map_only.os, 'killpg', kill)
    with pytest.raises(RuntimeError, match='포트 2000'):
        map_only.check_ports(2000)
    start.assert_not_called()
    kill.assert_not_called()


def test_stopping_an_exited_server_does_not_signal_a_reused_pid(monkeypatch):
    process = Mock(pid=1234)
    process.poll.return_value = 0
    kill = Mock()
    monkeypatch.setattr(map_only.os, 'killpg', kill)
    map_only.stop_server(process)
    map_only.stop_server(None)
    kill.assert_not_called()


def test_cleanup_escalates_only_for_the_launched_group(monkeypatch):
    process = Mock(pid=1234)
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired('carla', 6), 0]
    kill = Mock()
    monkeypatch.setattr(map_only.os, 'killpg', kill)
    map_only.stop_server(process)
    assert [call.args for call in kill.call_args_list] == [(1234, signal.SIGINT), (1234, signal.SIGTERM)]
