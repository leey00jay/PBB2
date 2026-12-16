"""서버 실행과 지도 조회를 대체해 시작 지도와 동기 설정을 검사한다."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from pbb_world import carla_server, world_setup


@pytest.mark.parametrize('headless', [False, True])
def test_start_directly_in_town10hd_opt(monkeypatch, tmp_path, headless):
    popen = Mock()
    monkeypatch.setattr(carla_server, 'port_free', lambda port: True)
    monkeypatch.setattr(carla_server.subprocess, 'Popen', popen)
    proc = carla_server.start_server(2300, tmp_path, headless=headless)
    assert proc is popen.return_value
    cmd = popen.call_args.args[0]
    assert cmd[1:3] == ['CarlaUE4', '/Game/Carla/Maps/Town10HD_Opt']
    assert [arg for arg in cmd if 'gc.TimeBetweenPurgingPendingKillObjects' in arg] == [
        '-ini:Engine:[/Script/Engine.GarbageCollectionSettings]:gc.TimeBetweenPurgingPendingKillObjects=900']
    assert '-carla-rpc-port=2300' in cmd and '-quality-level=Low' in cmd
    assert '-ResX=960' in cmd and '-ResY=540' in cmd
    assert ('-RenderOffScreen' in cmd) is headless


@pytest.mark.parametrize('prepare', [False, True])
@pytest.mark.parametrize('current, reload_needed', [
    ('Carla/Maps/Town10HD_Opt', False),
    ('/Game/Carla/Maps/Town10HD_Opt', False),
    ('Town10HD_Opt', False),
    ('Carla/Maps/Town10HD', True),
    ('Town10HD', True),
    ('Carla/Maps/Town02_Opt', True),
    ('Carla/Maps/OtherTown10HD_Opt', True),
])
def test_load_only_if_map_differs(monkeypatch, prepare, current, reload_needed):
    monkeypatch.setitem(sys.modules, 'carla', SimpleNamespace())
    client = Mock()
    initial = client.get_world.return_value
    initial.get_map.return_value.name = current
    expected = client.load_world.return_value if reload_needed else initial
    if prepare:
        original, settings = SimpleNamespace(), SimpleNamespace()
        expected.get_settings.side_effect = [original, settings]
        world, saved = world_setup.prepare_world(client)
        assert saved is original and settings.synchronous_mode
        assert settings.fixed_delta_seconds == .05 and settings.substepping
        assert settings.max_substep_delta_time == .01 and settings.max_substeps == 5
        expected.apply_settings.assert_called_once_with(settings)
        expected.tick.assert_called_once_with()
    else:
        world = carla_server.load_town(client)
    assert world is expected
    if reload_needed:
        client.load_world.assert_called_once_with('Town10HD_Opt')
        assert client.set_timeout.call_args_list == [call(120.), call(20.)]
    else:
        client.load_world.assert_not_called()
        client.set_timeout.assert_not_called()


@pytest.mark.parametrize('remaining', [set(), {10, 12}, {10, 11, 12, 13, 14}])
def test_clear_parked_layer_then_tick_then_disable_remaining(monkeypatch, remaining):
    labels = SimpleNamespace(Car=10, Truck=11, Bus=12, Motorcycle=13, Bicycle=14)
    layer = object()
    monkeypatch.setitem(sys.modules, 'carla', SimpleNamespace(
        CityObjectLabel=labels, MapLayer=SimpleNamespace(ParkedVehicles=layer)))
    world = Mock()

    def vehicles(label):
        if world.tick.called and label not in remaining:
            return []
        # 같은 ID가 여러 번 보고돼도 한 개로 센다.
        return [SimpleNamespace(id=label)] * 2

    world.get_environment_objects.side_effect = vehicles
    counts = world_setup.clear_parked_map_vehicles(world)
    reads = [call.get_environment_objects(label) for label in vars(labels).values()]
    expected = reads + [call.unload_map_layer(layer), call.tick()] + reads
    if remaining:
        expected.append(call.enable_environment_objects(remaining, False))
    assert world.mock_calls == expected
    assert counts == {'map_vehicles_before_unload': 5, 'unloaded_map_vehicles': 5 - len(remaining),
                      'disabled_map_vehicles': len(remaining)}


@pytest.mark.parametrize('task', ['record', 'lights_probe'])
def test_offline_tools_prepare_before_using_world(monkeypatch, tmp_path, task):
    from pbb_world import lights_probe, record
    monkeypatch.chdir(Path(__file__).resolve().parents[4])
    client = Mock()
    world = client.get_world.return_value
    world.get_map.return_value.name = 'Carla/Maps/Town10HD_Opt'
    world.get_environment_objects.return_value = []
    monkeypatch.setitem(sys.modules, 'carla', SimpleNamespace(
        Client=lambda *args: client, MapLayer=SimpleNamespace(ParkedVehicles='parking'),
        CityObjectLabel=SimpleNamespace(Car=1, Truck=2, Bus=3, Motorcycle=4, Bicycle=5)))
    if task == 'record':
        monkeypatch.setattr(sys, 'argv', ['record', '--no-server', '--name', 'offline', '--weather', 'day',
                                        '--out-root', str(tmp_path)])
        monkeypatch.setattr(record, 'connect', lambda *args: client)
        monkeypatch.setattr(record, 'weather_from', lambda preset: preset)
        monkeypatch.setattr(record, 'carla_transform_at', lambda *args: None)
        monkeypatch.setattr(record, 'spawn_ego', Mock(side_effect=RuntimeError('stop before spawn')))
        with pytest.raises(RuntimeError, match='stop before spawn'):
            record.main()
        next_step = 'set_weather'
    else:
        monkeypatch.setattr(sys, 'argv', ['lights_probe', '--out', str(tmp_path / 'lights.json')])
        for method in ('start_server', 'wait_server', 'stop_process'):
            monkeypatch.setattr(carla_server, method, Mock())
        world.get_actors.return_value.filter.return_value = []
        lights_probe.main()
        next_step = 'get_actors'
    client.load_world.assert_not_called()
    calls = [c[0] for c in world.method_calls if c[0] in ('tick', 'unload_map_layer', next_step)]
    assert calls == ['tick', 'unload_map_layer', 'tick', next_step]
    world.unload_map_layer.assert_called_once_with('parking')
    assert world.apply_settings.call_count == 2
