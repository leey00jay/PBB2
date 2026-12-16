"""마찰 시험 자료 경로·저장·중단 보존 검사. 서버/ROS 통신은 실행하지 않는다."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from pbb_world import friction_test as ft


@pytest.mark.parametrize('existing', ['summary', 'folder', 'symlink'])
def test_existing_artifacts_refused_without_changes(tmp_path, existing):
    out = tmp_path / 'measure.json'
    data = tmp_path / 'measure_data'
    if existing == 'summary':
        out.write_text('old evidence')
    elif existing == 'folder':
        data.mkdir()
        (data / 'evidence').write_text('old evidence')
    else:
        out.symlink_to(tmp_path / 'missing_target')
    with pytest.raises(FileExistsError):
        ft.create_artifact_dir(out)
    if existing == 'summary':
        assert out.read_text() == 'old evidence'
        assert not data.exists()
    elif existing == 'folder':
        assert (data / 'evidence').read_text() == 'old evidence'
        assert not out.exists()
    else:
        assert out.is_symlink() and not (tmp_path / 'missing_target').exists()
        assert not data.exists()


def test_separate_outputs_have_separate_data_and_logs(tmp_path):
    out1, data1 = ft.create_artifact_dir(tmp_path / 'a.json')
    out2, data2 = ft.create_artifact_dir(tmp_path / 'b.json')
    assert data1 != data2 and data1.name == 'a_data' and data2.name == 'b_data'
    ft.write_summary(out1, data1, {'status': 'COMPLETED', 'results': []})
    assert json.loads(out1.read_text())['status'] == 'COMPLETED'
    assert json.loads(out2.read_text())['status'] == 'PREPARED'
    assert not (data1 / 'summary.pending.json').exists()


def test_trial_flushes_samples_and_preserves_partial_failure(tmp_path):
    folder = tmp_path / 'trial'
    with pytest.raises(RuntimeError, match='test interruption'):
        with ft.TrialWriter(folder, {'kind': 'brake', 'friction': .25}) as writer:
            writer.append({'t': 1, 'x': 3, 'yaw': .1, 'speed': 8, 'ax': -3,
                           'control_applied': {'brake': 0}, 'control_next': {'brake': 1}})
            # 닫기 전에도 기록을 읽을 수 있어야 한다.
            assert len((folder / 'samples.jsonl').read_text().splitlines()) == 1
            raise RuntimeError('test interruption')
    metadata = json.loads((folder / 'metadata.json').read_text())
    assert metadata['status'] == 'ERROR' and metadata['samples'] == 1
    assert metadata['error'] == 'RuntimeError: test interruption'
    assert len((folder / 'samples.jsonl').read_text().splitlines()) == 1


def test_trial_completion_and_nonfinite_sample_rejection(tmp_path):
    with ft.TrialWriter(tmp_path / 'good', {'kind': 'curve'}) as writer:
        writer.append({'t': 1, 'x': 2, 'yaw': .3})
        writer.finish({'kind': 'curve', 'finished': True})
    result = json.loads((tmp_path / 'good/metadata.json').read_text())
    assert result['status'] == 'COMPLETED' and result['samples'] == 1
    assert result['summary']['finished'] is True
    with pytest.raises(ValueError):
        with ft.TrialWriter(tmp_path / 'bad', {}) as writer:
            writer.append({'t': float('nan')})
    assert json.loads((tmp_path / 'bad/metadata.json').read_text())['status'] == 'ERROR'
    assert (tmp_path / 'bad/samples.jsonl').read_text() == ''


def fake_world():
    settings = NS(synchronous_mode=True, fixed_delta_seconds=.05, substepping=True,
                  max_substep_delta_time=.01, max_substeps=5)
    weather = NS(cloudiness=10, precipitation=0, sun_altitude_angle=60, wetness=0)
    restored = []
    return NS(get_settings=lambda: settings, get_weather=lambda: weather,
              get_map=lambda: NS(name='Carla/Maps/Town10HD_Opt'), apply_settings=lambda s: restored.append(s),
              restored=restored)


@pytest.mark.parametrize('fail_trial', [None, 1])
def test_main_saves_settings_each_trace_and_partial_summary(monkeypatch, tmp_path, fail_trial):
    config = tmp_path / 'config'
    config.mkdir()
    points = [dict(x=0, y=0, yaw=0, s=0), dict(x=1, y=0, yaw=0, s=1)]
    (config / 'route.json').write_text(json.dumps({'points': points}))
    (config / 'scenario.json').write_text(json.dumps({'S2_ice': {'s_start': 214, 's_end': 252}}))
    monkeypatch.chdir(tmp_path)
    world = fake_world()
    started, stopped = [], []
    proc = object()

    def start(port, folder, **kwargs):
        started.append(folder)
        folder.mkdir()
        (folder / 'carla.log').write_text('fake server, no network')
        return proc

    def run(world, tracker, route, kind, friction, ice_s, writer):
        # 원본 설정을 바꿔도 시험은 저장한 사본을 이미 읽고 있다.
        (config / 'scenario.json').write_text('{}')
        assert ice_s == (214, 252)
        assert route['points'] == points
        writer.update(**ft.world_metadata(world),
                      vehicle={'blueprint': 'vehicle.lincoln.mkz_2020'},
                      test={'target_speed_mps': 30 / 3.6, 'friction': friction, 'ice_route_s': list(ice_s)})
        writer.append({'t': 1, 'x': 2, 'y': 3, 'yaw': .1, 'speed': 8, 'ax': -2,
                       'control_applied': {'brake': 0}, 'control_next': {'brake': 1}})
        if fail_trial is not None and len(calls) == fail_trial:
            raise RuntimeError('fake trial failure')
        calls.append(kind)
        return {'kind': kind, 'friction': friction, 'stopped': True}

    calls = []
    monkeypatch.setattr(ft, 'start_server', start)
    monkeypatch.setattr(ft, 'wait_server', lambda *a: None)
    monkeypatch.setattr(ft, 'connect', lambda *a: NS(get_server_version=lambda: '0.9.16', get_client_version=lambda: '0.9.16'))
    monkeypatch.setattr(ft, 'prepare_world', lambda *a: (world, 'original_settings'))
    monkeypatch.setattr(ft, 'clear_parked_map_vehicles', lambda *a: dict(
        map_vehicles_before_unload=47, unloaded_map_vehicles=44, disabled_map_vehicles=3))
    monkeypatch.setattr(ft, 'stop_process', lambda p: stopped.append(p))
    monkeypatch.setattr(ft, 'run_once', run)
    args = ['--out', 'comparison.json', '--frictions', '.25']
    if fail_trial is None:
        ft.main(args)
    else:
        with pytest.raises(RuntimeError, match='fake trial failure'):
            ft.main(args)
    data = tmp_path / 'comparison_data'
    result = json.loads((tmp_path / 'comparison.json').read_text())
    manifest = json.loads((data / 'manifest.json').read_text())
    assert started == [data / 'server'] and stopped == [proc]
    assert not (tmp_path / 'runs/world/friction_server').exists()
    assert world.restored == ['original_settings']
    assert manifest['simulation']['fixed_delta_seconds'] == .05
    assert manifest['map'] == 'Town10HD' and manifest['server_map'] == 'Carla/Maps/Town10HD_Opt'
    assert manifest['unloaded_map_vehicles'] == 44 and manifest['disabled_map_vehicles'] == 3
    assert manifest['carla_server_version'] == '0.9.16'
    assert manifest['weather']['sun_altitude_angle'] == 60
    assert set(manifest['config_sha256']) == {'route.json', 'scenario.json'}
    assert len(manifest['source_sha256']) == 4
    assert json.loads((data / 'config/scenario.json').read_text())['S2_ice']['s_start'] == 214
    if fail_trial is None:
        assert result['status'] == manifest['status'] == 'COMPLETED'
        assert len(result['results']) == 4
        assert calls == ['brake', 'brake', 'curve', 'curve']
    else:
        assert result['status'] == manifest['status'] == 'ERROR'
        assert len(result['results']) == 1
        assert len(manifest['trials']) == 2
        failed = data / manifest['trials'][-1]
        assert json.loads((failed / 'metadata.json').read_text())['status'] == 'ERROR'
        assert len((failed / 'samples.jsonl').read_text().splitlines()) == 1


def test_existing_output_rejected_before_server_start(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'old.json').write_text('preserved')
    called = []
    monkeypatch.setattr(ft, 'start_server', lambda *a, **k: called.append(True))
    with pytest.raises(FileExistsError):
        ft.main(['--out', 'old.json'])
    assert called == []
    assert (tmp_path / 'old.json').read_text() == 'preserved'


def test_recording_preserves_commands_ticks_and_existing_summary(monkeypatch, tmp_path):
    carla = pytest.importorskip('carla')
    observations = [(300, 30 / 3.6, 0), (305, 30 / 3.6, -3), (306, 4, -4), (307, 0, -4)]

    def make_run():
        world = fake_world()
        world.index, world.tick_count = -1, 0
        world.commands, world.initial_velocity = [], []

        def tick():
            world.index = min(world.index + 1, len(observations) - 1)
            world.tick_count += 1
            return world.tick_count

        def state():
            s, speed, accel = observations[max(0, world.index)]
            return NS(get_transform=lambda: carla.Transform(carla.Location(x=s)),
                      get_velocity=lambda: carla.Vector3D(x=speed),
                      get_acceleration=lambda: carla.Vector3D(x=accel),
                      get_angular_velocity=lambda: carla.Vector3D())

        world.tick = tick
        world.get_snapshot = lambda: NS(timestamp=NS(elapsed_seconds=1 + .05 * world.index),
            frame=100 + world.index, find=lambda actor_id: state())
        world.ego = NS(id=1, type_id='vehicle.lincoln.mkz_2020',
            get_transform=lambda: carla.Transform(), get_control=lambda: carla.VehicleControl(),
            get_physics_control=lambda: NS(mass=1500, wheels=[NS(tire_friction=3.5)] * 4),
            set_target_velocity=lambda velocity: world.initial_velocity.append(velocity.x),
            apply_control=lambda command: world.commands.append(ft.control_record(command)))
        tracker = NS(index=0, reset_to_s=lambda s: None, point_at=lambda s: (s, 0, 0, {'z': 0}),
                     locate=lambda x, y: (x, 0))
        return world, tracker

    monkeypatch.setattr(ft, 'spawn_ego', lambda world, *a, **k: world.ego)
    monkeypatch.setattr(ft, 'friction_box', lambda *a: (object(), (0, 0, 0, 22.5, 3)))
    monkeypatch.setattr(ft, 'vehicle_geometry', lambda *a: (2.86, 1.2, [[0, 1]]))
    monkeypatch.setattr(ft, 'destroy_actors', lambda *a: None)
    monkeypatch.setattr(ft, 'PathFollower', lambda *a, **k: NS(steer=lambda *a: .125, pedals=lambda *a: (.5, 0)))
    route = {'points': [{'x': 0, 'y': 0}, {'x': 1000, 'y': 0}]}
    world1, tracker1 = make_run()
    plain = ft.run_once(world1, tracker1, route, 'brake', .25, (214, 252))
    world2, tracker2 = make_run()
    with ft.TrialWriter(tmp_path / 'recorded', {'kind': 'brake', 'friction': .25}) as writer:
        recorded = ft.run_once(world2, tracker2, route, 'brake', .25, (214, 252), writer=writer)
        writer.finish(recorded)
    assert plain == recorded == {'kind': 'brake', 'friction': .25, 'brake_speed_kmh': 30.,
        'max_decel_mps2': 4., 'mean_decel_mps2': 83.33, 'stop_distance_m': 2., 'stopped': True}
    assert world1.commands == world2.commands
    assert [c['brake'] for c in world2.commands] == [0, 1, 1]
    assert [c['steer'] for c in world2.commands] == [.125, .125, .125]
    assert world1.tick_count == world2.tick_count == 5
    assert world1.initial_velocity == world2.initial_velocity == [pytest.approx(30 / 3.6)]
    rows = [json.loads(line) for line in (tmp_path / 'recorded/samples.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and [r['x'] for r in rows] == [300, 305, 306, 307]
    assert rows[0]['control_next'] == rows[1]['control_applied']
    assert rows[-1]['control_next'] is None
    assert {'x', 'y', 'z', 'yaw', 'vx', 'vy', 'az', 'ax', 'ay', 'frame'} <= set(rows[0])
    metadata = json.loads((tmp_path / 'recorded/metadata.json').read_text())
    assert metadata['sample_loop_end'] == 'stopped'
    assert metadata['measured_entry_speed_mps'] == pytest.approx(30 / 3.6)
    assert metadata['test']['target_speed_mps'] == pytest.approx(30 / 3.6)
    assert metadata['test']['max_ticks'] == 600
    assert metadata['test']['friction_box_route_s'] == [300, 345]
