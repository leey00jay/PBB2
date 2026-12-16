"""발행 자료 비동기 기록. ROS 생성 타입은 사용하되 노드/통신/GUI는 시작하지 않는다."""
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from pbb_world.live_recording import RecordingSink

ROOT = Path(__file__).resolve().parents[4]
CFG = json.loads((ROOT / 'config/sensors.json').read_text())
ROUTE = json.loads((ROOT / 'config/route.json').read_text())


def rows(folder, kind):
    return [json.loads(line) for line in (folder / f'{kind}.jsonl').read_text().splitlines()]


def test_roundtrip_copies_buffers_and_replay_schema(tmp_path):
    out = tmp_path / 'recording'
    recorder = RecordingSink(out, CFG, ROUTE)
    image = np.full((540, 960, 3), 70, np.uint8)
    rear = np.full((360, 640, 3), 20, np.uint8)
    cloud = np.array([[1., -2., 3., .25], [4., 5., -1., .75]], np.float32)
    stamp = 1.234567891
    assert recorder.on_front(12, stamp, image)
    assert recorder.on_rear(12, stamp, rear)
    assert recorder.on_lidar(12, stamp, cloud)
    assert recorder.on_imu(12, stamp, (1., 2., 9.8), (.1, .2, -.3))
    assert recorder.on_odometry(dict(stamp=stamp, frame=12, x=10., y=20., z=.3, yaw=.2,
        q=[0., 0., math.sin(.1), math.cos(.1)], vx=3., vy=.1, vz=0., wz=.2, route_s=100., cross_track=.1))
    assert recorder.on_v2x(dict(stamp=stamp, signal_id='958', state='GREEN', valid=True,
                              relevant_to_ego=False, confidence=1., source='v2x'))
    image[:] = 0
    cloud[:] = 0
    status = recorder.close(sensor_status={'front': {'count': 1, 'dropped': 0, 'error': None}})
    assert status['complete_for_published_samples']
    assert not status['worker_alive'] and status['pending'] == 0
    for kind in ('front', 'rear', 'lidar', 'imu', 'odometry', 'v2x'):
        assert rows(out, kind)[0]['stamp'] == stamp
        assert status['counts'][kind]['written'] == 1
    assert np.all(cv2.imread(str(out / rows(out, 'front')[0]['file'])) == 70)
    saved = np.load(out / rows(out, 'lidar')[0]['file'], allow_pickle=False)
    assert saved.dtype == np.float32 and saved.shape == (2, 4)
    assert saved[0].tolist() == [1., -2., 3., .25]
    assert rows(out, 'imu')[0]['gyro'] == [.1, .2, -.3]
    assert rows(out, 'odometry')[0]['q'] == [0., 0., math.sin(.1), math.cos(.1)]
    assert rows(out, 'v2x')[0]['state'] == 'GREEN'
    assert json.loads((out / 'route.json').read_text()) == ROUTE
    meta = json.loads((out / 'meta.json').read_text())
    assert meta['status'] == 'CLOSED'
    assert meta['recording'] == status
    assert meta['sensor_status']['front']['count'] == 1
    assert meta['sensors'] == CFG and len(meta['front_camera_K']) == 9


def test_queue_is_bounded_and_full_drops_are_counted(tmp_path):
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE, queue_size=1)
    entered, release = threading.Event(), threading.Event()
    write = recorder._write

    def blocked(*args):
        entered.set()
        assert release.wait(2)
        write(*args)

    recorder._write = blocked
    assert recorder.on_imu(1, 1, (0, 0, 0), (0, 0, 0))
    assert entered.wait(1)
    assert recorder.on_imu(2, 2, (0, 0, 0), (0, 0, 0))
    assert not recorder.on_imu(3, 3, (0, 0, 0), (0, 0, 0))
    assert recorder.queue.qsize() == 1
    release.set()
    status = recorder.close()
    assert status['counts']['imu']['received'] == 3
    assert status['counts']['imu']['written'] == 2
    assert status['counts']['imu']['dropped_full'] == 1
    assert not status['complete_for_published_samples']


def test_close_timeout_is_bounded_and_never_reported_complete(tmp_path):
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE, queue_size=2)
    entered, release = threading.Event(), threading.Event()
    write = recorder._write

    def blocked(*args):
        entered.set()
        assert release.wait(2)
        write(*args)

    recorder._write = blocked
    recorder.on_imu(1, 1, (0, 0, 0), (0, 0, 0))
    assert entered.wait(1)
    recorder.on_imu(2, 2, (0, 0, 0), (0, 0, 0))
    status = recorder.close(timeout=.01)
    assert status['worker_alive'] and status['close_timeout']
    assert not status['complete_for_published_samples']
    assert not recorder.on_imu(3, 3, (0, 0, 0), (0, 0, 0))
    release.set()
    recorder.thread.join(timeout=1)
    status = recorder.close()
    assert status['close_timeout'] and not status['worker_alive']
    assert status['counts']['imu']['dropped_shutdown'] == 1
    assert status['counts']['imu']['dropped_closed'] == 1
    assert json.loads((recorder.out / 'meta.json').read_text())['status'] == 'INCOMPLETE'


def test_existing_folder_and_duplicate_frame_do_not_overwrite(tmp_path):
    old = tmp_path / 'old'
    old.mkdir()
    (old / 'meta.json').write_text('existing evidence')
    with pytest.raises(FileExistsError):
        RecordingSink(old, CFG, ROUTE)
    assert (old / 'meta.json').read_text() == 'existing evidence'
    recorder = RecordingSink(tmp_path / 'new', CFG, ROUTE)
    recorder.on_front(1, 1, np.full((2, 2, 3), 10, np.uint8))
    recorder.on_front(1, 2, np.full((2, 2, 3), 99, np.uint8))
    status = recorder.close()
    assert status['counts']['front']['write_errors'] == 1
    assert len(rows(recorder.out, 'front')) == 1
    assert np.all(cv2.imread(str(recorder.out / 'front/00000001.png')) == 10)
    assert not status['complete_for_published_samples']


def test_writer_error_does_not_stop_other_streams(tmp_path):
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    recorder.on_lidar(1, 1, np.ones((3, 2), np.float32))
    recorder.on_imu(1, 1, (0, 0, 0), (0, 0, 0))
    status = recorder.close()
    assert status['counts']['lidar']['write_errors'] == 1
    assert status['counts']['imu']['written'] == 1
    assert 'lidar shape' in status['last_error']
    assert not status['complete_for_published_samples']


def test_nonmonotonic_stamp_is_visible_in_status(tmp_path):
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    recorder.on_imu(2, 2, (0, 0, 0), (0, 0, 0))
    recorder.on_imu(1, 1, (0, 0, 0), (0, 0, 0))
    status = recorder.close()
    assert status['counts']['imu']['out_of_order'] == 1
    assert len(rows(recorder.out, 'imu')) == 2
    assert not status['complete_for_published_samples']


def fake_node():
    published = {}

    def create_publisher(type_, topic, qos):
        published[topic] = []
        return NS(publish=lambda msg: published[topic].append(msg))

    return NS(context=NS(ok=lambda: True), create_publisher=create_publisher), published


def test_recorded_front_is_after_filter_and_matches_published_stamp_and_lidar(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    node, published = fake_node()
    sink = bridge.RosSink(node, CFG, recorder)
    sink.front_filter = lambda image, stamp: np.full_like(image, 42)
    sink.on_front(10, 12.34567891234, np.zeros((540, 960, 3), np.uint8))
    points = np.array([[1.2345678901, -2., 3., .1]], np.float64)
    sink.on_lidar(10, 12.34567891234, points)
    sink.on_imu(10, 12.34567891234, (1., 2., 3.), (.1, .2, .3))
    recorder.close()
    front = published['/sensors/front/image_raw'][0]
    image = np.frombuffer(front.data, np.uint8).reshape(front.height, front.width, 3)
    assert np.all(image == 42)
    item = rows(recorder.out, 'front')[0]
    assert np.array_equal(cv2.imread(str(recorder.out / item['file'])), image)
    assert item['stamp'] == bridge.stamp_seconds(front.header.stamp)
    cloud = published['/sensors/lidar/points'][0]
    assert np.array_equal(np.load(recorder.out / rows(recorder.out, 'lidar')[0]['file'], allow_pickle=False),
                          np.frombuffer(cloud.data, np.float32).reshape(-1, 4))
    imu = published['/sensors/imu'][0]
    assert rows(recorder.out, 'imu')[0]['gyro'][2] == imu.angular_velocity.z


def test_default_sink_does_not_record_and_unpublished_samples_are_not_saved(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    node, published = fake_node()
    sink = bridge.RosSink(node, CFG)
    assert sink.recorder is None
    sink.on_front(1, 1, np.zeros((2, 2, 3), np.uint8))
    assert len(published['/sensors/front/image_raw']) == 1
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    sink.recorder = recorder
    node.context.ok = lambda: False
    sink.on_front(2, 2, np.zeros((2, 2, 3), np.uint8))
    sink.on_lidar(2, 2, np.zeros((1, 4), np.float32))
    status = recorder.close()
    assert status['counts']['front']['received'] == status['counts']['lidar']['received'] == 0


def test_v2x_record_uses_published_message_and_replay_strings(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    node = bridge.WorldBridge.__new__(bridge.WorldBridge)
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    node.recording = recorder
    node.v2x_lights = [('958', NS(get_state=lambda: 'Green'))]
    messages = []
    node.v2x_pub = NS(publish=lambda msg: messages.append(msg))
    node.publish_v2x(bridge.stamp(1.234567891))
    recorder.close()
    item = rows(recorder.out, 'v2x')[0]
    assert item['state'] == 'GREEN' and item['signal_id'] == '958'
    assert item['stamp'] == bridge.stamp_seconds(messages[0].header.stamp)
    assert item['valid'] is True and item['source'] == 'v2x'


def test_active_sensor_worker_prevents_complete_recording_claim(tmp_path):
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    status = recorder.close(sensor_status={'front': {'worker_alive': True, 'dropped': 0, 'error': None}})
    assert not status['complete_for_published_samples']
    assert not status['sensor_workers_stopped']


@pytest.mark.parametrize('enabled', [False, True])
def test_launcher_forwards_opt_in_recording_flag(monkeypatch, tmp_path, enabled):
    from pbb_world import launcher
    import shutil
    (tmp_path / 'config').mkdir()
    for name in launcher.CONFIG_NAMES:
        shutil.copyfile(ROOT / 'config' / f'{name}.json', tmp_path / 'config' / f'{name}.json')
    commands = []

    def start(self, name, cmd):
        commands.append(cmd)
        (self.run_dir / 'ready.json').write_text(json.dumps({'wheelbase_m': 2.86,
            'map': 'Town10HD', 'server_map': 'Carla/Maps/Town10HD_Opt',
            'max_steer_angle_rad': 1.2, 'steering_curve_kmh': []}))
        (self.run_dir / 'run_end.json').write_text(json.dumps({'reason': 'zone_end'}))
        proc = NS(poll=lambda: None)
        self.items.append((name, proc, None))
        return proc

    monkeypatch.setattr(launcher.Procs, 'start', start)
    monkeypatch.setattr(launcher.Procs, 'dead', lambda self: [])
    monkeypatch.setattr(launcher.Procs, 'stop_all', lambda self: [])
    monkeypatch.setattr(launcher, 'module_exists', lambda *a: False)
    args = ['--project-dir', str(tmp_path), '--no-server', '--no-hud', '--nodes', 'none']
    if enabled:
        args.append('--record-sensors')
    assert launcher.main(args) == 0
    assert f'record_sensors:={str(enabled).lower()}' in commands[0]
    result = json.loads(next((tmp_path / 'runs').glob('*/result.json')).read_text())
    assert result['args']['record_sensors'] is enabled
    manifest = json.loads(next((tmp_path / 'runs').glob('*/run_manifest.json')).read_text())
    assert manifest['server_map'] == result['ready']['server_map'] == 'Carla/Maps/Town10HD_Opt'
    if enabled:
        assert result['sensor_recording']['complete_for_published_samples'] is False
    else:
        assert 'sensor_recording' not in result


@pytest.mark.parametrize('mode,stages', [
    ('plain', 'received unfiltered publish_begin publish_end done'),
    ('filtered', 'received filter_begin filter_end publish_begin publish_end record_begin done'),
    ('closed', 'received unfiltered context_closed'),
    ('filter_error', 'received filter_begin error'),
    ('publish_error', 'received unfiltered publish_begin error'),
    ('record_error', 'received unfiltered publish_begin publish_end record_begin error'),
])
def test_front_trace_order_and_failure(tmp_path, mode, stages):
    import csv
    bridge = pytest.importorskip('pbb_world.bridge')
    node, published = fake_node()
    node.run_dir = tmp_path
    sink = bridge.RosSink(node, CFG)

    def fail(*args):
        raise RuntimeError('front trace test')

    if mode == 'filtered':
        sink.front_filter = lambda bgr, t: bgr
        sink.recorder = NS(on_front=lambda *args: None)
    elif mode == 'closed':
        node.context.ok = lambda: False
    elif mode == 'filter_error':
        sink.front_filter = fail
    elif mode == 'publish_error':
        sink.front_pub.publish = fail
    elif mode == 'record_error':
        sink.recorder = NS(on_front=fail)
    image = np.zeros((2, 2, 3), np.uint8)
    for frame in (21, 23):
        if mode.endswith('_error'):
            with pytest.raises(RuntimeError, match='front trace test'):
                sink.on_front(frame, frame*.05, image)
        else:
            sink.on_front(frame, frame*.05, image)
    with (tmp_path/'bridge_front.csv').open() as f:
        log = list(csv.DictReader(f))
    assert [r['stage'] for r in log] == stages.split()*2
    assert [int(r['frame']) for r in log] == [n for n in (21, 23) for _ in stages.split()]
    t = [float(r['wall_time']) for r in log]
    assert t == sorted(t)
    for i, r in enumerate(log):
        assert float(r['sim_time']) == pytest.approx(int(r['frame'])*.05)
        if r['stage'].endswith('_end'):
            assert 0 <= float(r['elapsed_ms']) <= (t[i]-t[i-1])*1000 + .002
    assert len(published['/sensors/front/image_raw']) == (2 if 'publish_end' in stages else 0)


def test_front_trace_io_failure_does_not_block_publication(tmp_path):
    bridge = pytest.importorskip('pbb_world.bridge')
    node, published = fake_node()
    node.run_dir = tmp_path/'missing'
    sink = bridge.RosSink(node, CFG)
    sink.on_front(1, 1., np.zeros((2, 2, 3), np.uint8))
    assert len(published['/sensors/front/image_raw']) == 1
