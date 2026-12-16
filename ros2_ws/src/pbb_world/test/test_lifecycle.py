"""CARLA/ROS 통신 없이 종료·단독 구간·평가 전용 정보 경계를 검사한다."""
import ast
import io
import json
import signal
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from pbb_world import director as director_module
from pbb_world.director import Director
from pbb_world import launcher

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize('reason,status,code', [
    ('scenario_end', 'RECORDED', 0), ('zone_end', 'RECORDED', 0),
    ('timeout', 'TIMEOUT', 124), ('s4_timeout', 'TIMEOUT', 124),
    ('ctrl_c', 'INTERRUPTED', 130), ('sigterm', 'INTERRUPTED', 143),
    ('hud_closed', 'ABORTED', 130), ('bridge_exited_0', 'ERROR', 1),
    ('planning_exited_1', 'ERROR', 1)])
def test_exit_status_contract(reason, status, code):
    assert launcher.outcome(reason) == (status, code)


@pytest.mark.parametrize('reason,expected', [('route_end', 'scenario_end'),
    ('stopped_after_s4', 'scenario_end'), ('s4_timeout', 's4_timeout'), ('zone_end', 'zone_end')])
def test_director_end_reason_reaches_launcher(tmp_path, reason, expected):
    d = Director.__new__(Director)
    d.run_dir, d.selected_zone, d.sim = tmp_path, '', 9
    d.events = io.StringIO()
    d._finish(reason, 9, 772)
    assert launcher.completion_reason(tmp_path / 'run_end.json') == expected
    assert json.loads(d.events.getvalue())['reason'] == reason
    assert not (tmp_path / 'run_end.json.tmp').exists()


def test_old_completion_without_reason_is_not_assumed_success(tmp_path):
    path = tmp_path / 'run_end.json'
    path.write_text('{"stamp": 9}')
    with pytest.raises(ValueError):
        launcher.completion_reason(path)


@pytest.mark.parametrize('selected', ['S1', 'S2', 'S3', 'S5', 'S4'])
def test_selected_zone_only_enables_its_actors(monkeypatch, selected):
    sc = json.loads((ROOT / 'config/scenario.json').read_text())
    d = Director.__new__(Director)
    d.selected_zone, d.sc, d.world, d.ego = selected, sc, object(), object()
    d.ego = NS(get_physics_control=lambda: NS(wheels=[NS(tire_friction=3.5)]))
    d.start_s = max(0, next(z['s_start'] for z in sc['zones'] if z['name'] == selected) - 40)
    d.roles = {}
    d.b = NS(seed=9, choices={}, lights=json.loads((ROOT / 'config/traffic_lights.json').read_text())['lights'],
             sensor_cfg={'front_camera': {'width': 16, 'height': 16}})
    placed = []
    d._place_static = lambda: None
    d._place_ice = lambda: placed.append('ice')
    monkeypatch.setattr(director_module, 'FirstRedLight', lambda *a, **k: 'red')
    monkeypatch.setattr(director_module, 'TruthWriter', lambda *a, **k: None)
    monkeypatch.setattr(director_module, 'Contamination', lambda *a, **k: None)
    d._setup()
    assert d.b.choices == dict(stopped_hold_s=10, max_red_s=22., oncoming_speed_kmh=39)
    assert d.s3['oncoming_speed_kmh'] == 39 and sc['S3_oncoming']['oncoming_speed_kmh'] == 30
    assert d.normal_friction == 3.5
    assert bool(placed) is (selected == 'S2')
    assert (d.red is not None) is (selected == 'S1')
    assert (d.onc_state == 'wait') is (selected == 'S3')
    assert (d.walker_state == 'wait') is (selected == 'S5')
    assert (d.follow_state == 'wait') is (selected == 'S5')


def test_ice_only_places_friction_and_reports_entry_exit(monkeypatch):
    d = Director.__new__(Director)
    d.ice = json.loads((ROOT / 'config/scenario.json').read_text())['S2_ice']
    d.world, d.actors, d.events = object(), [], io.StringIO()
    d.tr = NS(point_at=lambda s: (0, 0, 0, {'z': 1.25}))
    trigger = object()

    def friction(world, tracker, start, end, value):
        assert (start, end, value) == (d.ice['s_start'], d.ice['s_end'], d.ice['friction'])
        return trigger, (0, 0, 0, 18.4, 4.7)

    monkeypatch.setattr(director_module, 'friction_box', friction)
    d._place_ice()
    assert d.actors == [trigger]
    assert json.loads(d.events.getvalue())['cones'] == 0

    d.traffic = None
    d.ice_inside, d.red, d.zone, d.selected_zone, d.ended = False, None, 'S2', '', True
    d.gt_file = io.StringIO()
    d.truth = NS(collect=lambda *args: {})
    d._zones = d._weather = d._oncoming = d._pedestrian = d._follower = d._s4 = lambda *args: None
    d._title = lambda: '블랙아이스'
    messages = []
    d.String, d.status_pub = NS, NS(publish=messages.append)
    d.normal_friction, d.ticks = 3.5, 3
    for x in (-20, 0, 20):
        ego = NS(get_transform=lambda: NS(location=NS(x=x, y=0)))
        d.after_tick(len(messages), None, ego, 230, 7)
    assert [json.loads(m.data)['ice_inside'] for m in messages] == [False, True, False]
    assert all(json.loads(m.data)['normal_friction'] == 3.5 and
               json.loads(m.data)['ice_friction'] == d.ice['friction'] for m in messages)
    assert all(json.loads(m.data)['ice_floor'] == [0, 0, 0, 18.4, 4.7, 1.25] for m in messages)
    assert [json.loads(line)['event'] for line in d.events.getvalue().splitlines()] == [
        'ice_placed', 'ice_enter', 'ice_exit']


def test_s4_timeout_is_distinct_from_stopped_completion(tmp_path):
    d = Director.__new__(Director)
    d.run_dir, d.selected_zone, d.sim = tmp_path, 'S4', 46
    d.events = io.StringIO()
    d.s4 = {'trigger_ego_s': 705}
    d.contam_on, d.ended, d.stop_since = True, False, None
    d.contam = NS(start=0)
    d._s4(46, 710, 1.)
    assert launcher.completion_reason(tmp_path / 'run_end.json') == 's4_timeout'


def test_pedestrian_clear_event_requires_leaving_far_lane_edge():
    d = Director.__new__(Director)
    d.carla = NS()
    d.events, d.sim = io.StringIO(), 3
    d.s5 = {'pedestrian_s': 557, 'reaction_s': .4, 'assumed_decel_mps2': 5,
            'trigger_margin_m': 6, 'pedestrian_speed_mps': 2}
    d.walker_state, d.walk_start, d.walk_lane = 'in_lane', 1, (0, 0, 0, 3.5)
    d.walker = NS(id=3)
    # map +y(왼쪽)으로 건너서 차로 반폭+몸 여유 0.3m 밖으로 나감
    state = NS(get_transform=lambda: NS(location=NS(x=0, y=-2.1)))
    d._pedestrian(3, NS(find=lambda actor: state), 540, 0, None)
    assert d.walker_state == 'cleared'
    assert json.loads(d.events.getvalue())['event'] == 'pedestrian_clear_path'


def test_follower_release_setting_is_used(monkeypatch):
    d = Director.__new__(Director)
    d.carla, d.s5, d.follow_state, d.follower = NS(), {'follower_release_s': 640}, 'on', NS(id=8)
    d.events, d.sim = io.StringIO(), 9
    destroyed = []
    monkeypatch.setattr(director_module, 'destroy_actors', lambda actors: destroyed.extend(actors))
    d._follower(None, 640, 0, None)
    assert [a.id for a in destroyed] == [8]
    assert d.follow_state == 'off' and d.follower is None


@pytest.mark.parametrize('finish,expected,code', [('timeout', 'TIMEOUT', 124),
    ('hud_closed', 'ABORTED', 130), ('planning_dead', 'ERROR', 1), ('sigterm', 'INTERRUPTED', 143),
    ('s4_timeout', 'TIMEOUT', 124), ('route_end', 'RECORDED', 0),
    ('mutated_config', 'INVALID_CONFIGURATION', 1)])
def test_launcher_main_cleans_and_records_real_outcome(monkeypatch, tmp_path, finish, expected, code, capsys):
    config = tmp_path / 'config'
    config.mkdir()
    for name in ('route', 'scenario', 'traffic_lights', 'sensors', 'planning', 'perception', 'control'):
        (config / (name + '.json')).write_text('{}')
    cleaned, terminations = [], []

    def start(self, name, cmd):
        if name == 'bridge':
            assert 'seed:=9' in cmd
            assert ('background_traffic:=false' if finish == 'route_end' else 'background_traffic:=true') in cmd
        ready = dict(seed=9, wheelbase_m=2.86, max_steer_angle_rad=1.2, steering_curve_kmh=[])
        (self.run_dir / 'ready.json').write_text(json.dumps(ready))
        if finish in ('s4_timeout', 'route_end'):
            (self.run_dir / 'run_end.json').write_text(json.dumps({'reason': finish}))
        proc = NS(poll=lambda: None)
        self.items.append((name, proc, None))
        return proc

    def dead(self):
        if finish == 'sigterm':
            launcher.on_terminate(signal.SIGTERM, None)
        if finish == 'mutated_config':
            (config / 'planning.json').write_text('{"changed": true}')
            return [('hud', 0)]
        return {'hud_closed': [('hud', 0)], 'planning_dead': [('planning', 1)]}.get(finish, [])

    def evaluate(*args, **kwargs):
        terminations.append(kwargs['termination'])
        return {'pass_all': False}

    counter = iter(range(100))
    monkeypatch.setattr(launcher.Procs, 'start', start)
    monkeypatch.setattr(launcher.Procs, 'dead', dead)
    monkeypatch.setattr(launcher.Procs, 'stop_all', lambda self: cleaned.append(True) or [])
    monkeypatch.setattr(launcher, 'module_exists', lambda *a: False)
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: next(counter))
    monkeypatch.setattr(launcher.time, 'sleep', lambda *a: None)
    monkeypatch.setattr('pbb_world.evaluate.evaluate_run', evaluate)
    previous = signal.getsignal(signal.SIGTERM)
    timeout = '.01' if finish == 'timeout' else '50'
    actual = launcher.main(['--project-dir', str(tmp_path), '--no-server', '--no-hud',
                            '--timeout', timeout, '--nodes', 'none', '--seed', '9']
                           + (['--traffic', 'off'] if finish == 'route_end' else []))
    assert capsys.readouterr().out.splitlines()[0] == '실행 번호(seed): 9'
    manifest = json.loads(next((tmp_path / 'runs').glob('*/run_manifest.json')).read_text())
    assert manifest['seed'] == manifest['args']['seed'] == 9
    result = json.loads(next((tmp_path / 'runs').glob('*/result.json')).read_text())
    assert actual == code and result['status'] == expected
    assert cleaned == [True] and terminations == [result['end_reason']]
    assert signal.getsignal(signal.SIGTERM) == previous
    assert result['evaluation']['pass_all'] is False
    if finish == 'mutated_config':
        assert result['configuration_changes'] == ['planning.json']


def test_cleanup_continues_after_one_child_error(monkeypatch, tmp_path):
    p = launcher.Procs(tmp_path, {})
    logs = [io.StringIO(), io.StringIO()]
    p.items = [('first', NS(name='first'), logs[0]), ('second', NS(name='second'), logs[1])]
    stopped = []

    def stop(proc, **kwargs):
        stopped.append(proc.name)
        if proc.name == 'second':
            raise RuntimeError('test cleanup failure')

    monkeypatch.setattr(launcher, 'stop_process', stop)
    assert len(p.stop_all()) == 1
    assert stopped == ['second', 'first']
    assert all(log.closed for log in logs)


@pytest.mark.parametrize('inside,key', [(False, 'q'), (True, 'Q')])
def test_hud_five_lines_and_rear_without_window(monkeypatch, inside, key):
    import numpy as np
    monkeypatch.delenv('PBB_HUD_SAVE_EVERY', raising=False)
    hud = pytest.importorskip('pbb_world.hud')
    node = hud.Hud.__new__(hud.Hud)
    node.quit, node.window_seen = False, True
    node.front = np.zeros((540, 960, 3), np.uint8)
    node.frames = hud.HudFrames()
    node.rear = np.full((360, 640, 3), 123, np.uint8)
    node.status, node.speed, node.blink = {'zone': 'S2', 'ice_inside': inside}, 5, 0
    node.status.update(normal_friction=3.5, ice_friction=0.19)
    node.cam = json.loads((ROOT / 'config/sensors.json').read_text())['front_camera']
    node.plan = NS(reason='FOLLOW', target_speed_mps=6, path_source='fused')
    node.ctrl = NS(hazard_lights=True, horn=True)
    node.perc = NS(lane=NS(valid=True, centerline=[NS(x=x, y=0, z=0) for x in (6, 15)]),
                   traffic_light=NS(valid=True, state=1, source='v2x'),
                   sensors=[NS(sensor_name='front_camera', status=1)])
    shown, labels = [], []
    put = hud.cv2.putText

    def capture(img, text, pos, font, scale, color, thickness):
        if color == hud.WHITE and pos[0] == 16:
            labels.append(text)
        return put(img, text, pos, font, scale, color, thickness)

    monkeypatch.setattr(hud.cv2, 'putText', capture)
    monkeypatch.setattr(hud.cv2, 'imshow', lambda name, img: shown.append(img))
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *args: 1)
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda *args: ord(key))
    node.draw()
    assert node.quit and len(shown) == 1
    assert labels == ['zone: S2 on ice' if inside else 'zone: S2 black ice', 'state: FOLLOW',
                      'speed: 18.0 / 21.6 km/h', 'light: RED (v2x)   path: fused   camera: OK',
                      'road friction: 0.19 (5% of normal)' if inside else 'road friction: 3.50']
    img = shown[0]
    assert np.all(img[400:525, 715:945] == 123)
    assert np.all(img[360, 480] == (0, 255, 0))
    for color in [(0, 165, 255), (0, 0, 255)]:
        assert np.any(np.all(img[480:, :400] == color, axis=2))
    assert not node.front.any()


def test_hud_window_close_stops_before_redrawing(monkeypatch):
    hud = pytest.importorskip('pbb_world.hud')
    node = hud.Hud.__new__(hud.Hud)
    node.quit = False
    node.window_seen = True
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *a: 0)
    node.draw()
    assert node.quit


def test_autonomy_has_no_scenario_or_groundtruth_input():
    for name in ('pbb_perception', 'pbb_planning', 'pbb_control'):
        for path in (ROOT / 'ros2_ws/src' / name / name).glob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert '/scenario/' not in node.value, str(path)
                    assert 'scenario.json' not in node.value, str(path)
                    assert 'groundtruth.jsonl' not in node.value, str(path)


def test_no_director_route_end_waits_for_three_seconds_at_stop(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    node = bridge.WorldBridge.__new__(bridge.WorldBridge)
    node.get_parameter = lambda name: NS(value='')
    node.scenario = {'zones': []}
    node.tracker = NS(length=772)
    node.route_stop_since, node.run_dir = None, tmp_path
    node._no_director_end(1, 770, 1)
    node._no_director_end(2, 770, 0)
    node._no_director_end(4.9, 770, 0)
    assert not (tmp_path / 'run_end.json').exists()
    node._no_director_end(5, 770, 0)
    assert launcher.completion_reason(tmp_path / 'run_end.json') == 'scenario_end'
    assert json.loads((tmp_path / 'run_end.json').read_text())['reason'] == 'route_end'


def test_no_director_zone_end_is_explicit(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    node = bridge.WorldBridge.__new__(bridge.WorldBridge)
    node.get_parameter = lambda name: NS(value='S3')
    node.scenario = {'zones': [{'name': 'S3', 's_end': 400}]}
    node.tracker = NS(length=772)
    node.route_stop_since, node.run_dir = None, tmp_path
    node._no_director_end(1, 400, 2)
    assert launcher.completion_reason(tmp_path / 'run_end.json') == 'zone_end'


def test_first_light_configuration_keeps_existing_15_3_timing(monkeypatch):
    from pbb_world.redlight import FirstRedLight
    sc = json.loads((ROOT / 'config/scenario.json').read_text())['first_red_light']
    assert sc['max_red_s'] == 15 and sc['stopped_hold_s'] == 3
    assert 'red_time_s' not in sc
    carla = pytest.importorskip('carla')
    light = NS(get_opendrive_id=lambda: '958', freeze=lambda frozen: None, set_state=lambda state: None)
    light.get_group_traffic_lights = lambda: [light]
    world = NS(get_actors=lambda: NS(filter=lambda pattern: [light]))
    red = FirstRedLight(world, '958', sc['stop_line_s'], sc['trigger_s'], max_red_s=sc['max_red_s'], hold_s=sc['stopped_hold_s'])
    event = red.update(0, 77.5, 5)[0]
    assert event['max_red_s'] == 15 and event['stopped_hold_s'] == 3
    assert event['mode'] == 'staged_first_junction'
    assert red.update(10, 127.3, 0) == []
    assert red.update(12.99, 127.3, 0) == []
    assert red.update(13, 127.3, 0)[0]['trigger'] == 'stopped_hold'
    assert red.phase == 'green'
    assert red.update(14, 176, 5)[0]['event'] == 'first_light_released_to_normal_cycle'
    red = FirstRedLight(world, '958', sc['stop_line_s'], sc['trigger_s'])
    red.update(0, 77.5, 5)
    assert red.update(14.99, 90, 5) == []
    assert red.update(15, 90, 5)[0]['trigger'] == 'max_red_time'


def test_config_change_remains_invalid_after_restoring_original(tmp_path):
    project, run = tmp_path / 'project', tmp_path / 'run'
    (project / 'config').mkdir(parents=True)
    (run / 'config').mkdir(parents=True)
    for name in launcher.CONFIG_NAMES:
        for base in (project, run):
            (base / 'config' / f'{name}.json').write_text('{}')
    manifest = {'config_checks': []}
    assert launcher.check_configuration(manifest, project, run, 'start') == []
    (project / 'config/scenario.json').write_text('{"edited":true}')
    assert launcher.check_configuration(manifest, project, run, 'before_nodes') == ['scenario.json']
    (project / 'config/scenario.json').write_text('{}')
    assert launcher.check_configuration(manifest, project, run, 'end') == []
    assert manifest['configuration_unchanged'] is False


@pytest.mark.parametrize('visibility', [0, -1])
def test_hud_initial_unshown_or_unsupported_window_does_not_quit(monkeypatch, visibility):
    hud = pytest.importorskip('pbb_world.hud')
    node = hud.Hud.__new__(hud.Hud)
    node.quit, node.window_seen = False, False
    node.front = node.rear = node.perc = node.plan = node.ctrl = None
    node.status, node.speed, node.blink = {}, 0, 0
    calls = []
    monkeypatch.setattr(hud.cv2, 'imshow', lambda *a: calls.append('show'))
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda *a: -1)
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *a: calls.append('property') or visibility)
    node.draw()
    assert calls == ['show', 'property']
    assert not node.quit and not node.window_seen


def test_hud_checks_closure_only_after_window_has_been_visible(monkeypatch):
    hud = pytest.importorskip('pbb_world.hud')
    node = hud.Hud.__new__(hud.Hud)
    node.quit, node.window_seen = False, False
    node.front = node.rear = node.perc = node.plan = node.ctrl = None
    node.status, node.speed, node.blink = {}, 0, 0
    states, shown = iter([0, 1, 0]), []
    monkeypatch.setattr(hud.cv2, 'imshow', lambda *a: shown.append(True))
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda *a: -1)
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *a: next(states))
    node.draw()
    assert not node.quit and not node.window_seen
    node.draw()
    assert not node.quit and node.window_seen
    node.draw()
    assert node.quit and len(shown) == 2


def test_hud_disappeared_window_after_visible_exits_without_recreating(monkeypatch):
    hud = pytest.importorskip('pbb_world.hud')
    node = hud.Hud.__new__(hud.Hud)
    node.quit, node.window_seen = False, True

    def missing(*args):
        raise hud.cv2.error('window no longer exists')

    monkeypatch.setattr(hud.cv2, 'getWindowProperty', missing)
    node.draw()
    assert node.quit


@pytest.mark.parametrize('kmh', [30, 35, 40])
def test_locked_oncoming_velocity_and_log(kmh):
    class Lights(int):
        Position, LowBeam = 1, 2

    d = Director.__new__(Director)
    d.s3 = dict(json.loads((ROOT / 'config/scenario.json').read_text())['S3_oncoming'],
                oncoming_speed_kmh=kmh)
    velocities = []
    d.carla = NS(Vector3D=NS, VehicleControl=NS, VehicleLightState=Lights)
    d.onc = NS(id=1, set_target_velocity=velocities.append, apply_control=lambda c: None,
               set_light_state=lambda lights: None)
    d.onc_path = NS(steer=lambda *args: 0, pedals=lambda *args: (0, 0), remaining=lambda: 100)
    d.onc_state, d.onc_logged75, d.events = 'lock', False, io.StringIO()
    d._s_of = lambda *args: 368
    tf = NS(location=NS(x=0, y=0), rotation=NS(yaw=0), get_forward_vector=lambda: NS(x=-1, y=0))
    snap = NS(find=lambda actor: NS(get_transform=lambda: tf, get_velocity=lambda: NS(x=-9, y=0, z=-1)))
    for s in (292, 293, 294):
        d._oncoming(0, snap, s, 5)
    assert velocities == [NS(x=-kmh / 3.6, y=0, z=-1)] * 3
    record = json.loads(d.events.getvalue())
    assert record['ego_s'] == 293 and record['target_kmh'] == kmh
    assert record['oncoming_speed_kmh'] == 32.4
