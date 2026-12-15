import json
from pathlib import Path
from types import SimpleNamespace
import time

import carla
import cv2
import numpy as np
import pytest
from rclpy.serialization import serialize_message, deserialize_message
from sensor_msgs.msg import Image, CameraInfo
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from pp_control.camera_data import (CameraConfig, CameraRecorder, calibration, messages,
    optical_transform, base_transform, rotation_quaternion, inspect_capture, read_jsonl)


def packet(frame=100, timestamp=5., config=None):
    config = config or CameraConfig(width=160, height=90)
    raw = np.zeros((config.height, config.width, 4), dtype=np.uint8)
    raw[:] = [11, 22, 133, 255]
    return SimpleNamespace(frame=frame, timestamp=timestamp, width=config.width,
        height=config.height, raw_data=raw.tobytes(),
        transform=carla.Transform(carla.Location(x=config.x_m, z=config.z_m)))


@pytest.mark.parametrize('settings', [{'fps': 7.}, {'fov_deg': float('nan')}, {'width': 50}, {'pitch_deg': 90}])
def test_bad_camera_config_is_rejected_before_launch(settings):
    with pytest.raises(ValueError):
        CameraConfig(**settings)


def test_camera_intrinsics_and_optical_axes_match_projection():
    config = CameraConfig(width=960, height=540, fov_deg=90)
    mount = carla.Transform(carla.Location(x=1.6, z=1.7))
    meta = calibration(config, mount.get_matrix())
    assert meta['K'][0] == pytest.approx(480)
    assert meta['K'][2:6] == pytest.approx([480, 0, 480, 270])
    t = np.asarray(meta['T_base_link_from_optical'])
    assert t @ [0, 0, 10, 1] == pytest.approx([11.6, 0, 1.7, 1])
    assert t @ [2, 1, 10, 1] == pytest.approx([11.6, -2, .7, 1])
    assert np.linalg.det(t[:3, :3]) == pytest.approx(1)
    q = rotation_quaternion(t)
    assert np.abs(q) == pytest.approx([.5]*4)
    body = carla.Transform(carla.Location(x=10, y=20, z=.6), carla.Rotation(yaw=30, pitch=5, roll=-2))
    expected = base_transform(body.get_matrix()) @ t
    actual = optical_transform(np.asarray(body.get_matrix()) @ np.asarray(mount.get_matrix()))
    assert actual == pytest.approx(expected)


def test_camera_messages_preserve_measured_stamp_channels_and_calibration():
    meta = calibration(CameraConfig(width=160, height=90), np.eye(4))
    pixels = np.zeros((90, 160, 3), dtype=np.uint8)
    pixels[:] = [11, 22, 133]
    image, info = messages(pixels, 5.125, meta)
    image = deserialize_message(serialize_message(image), Image)
    info = deserialize_message(serialize_message(info), CameraInfo)
    assert image.header == info.header
    assert image.header.stamp.sec == 5 and image.header.stamp.nanosec == 125000000
    assert image.encoding == 'bgr8' and image.step == 480
    assert bytes(image.data[:3]) == bytes([11, 22, 133])
    assert list(info.k) == pytest.approx(meta['K']) and info.header.frame_id == 'front_camera_optical'


def test_full_resolution_message_owns_all_pixels_after_source_buffer_changes():
    # The small synthetic frames did not expose full-size buffer overhead.
    # Verify the bulk-copy path preserves every pixel and owns its storage.
    meta = calibration(CameraConfig(), np.eye(4))
    pixels = np.arange(540*960*3, dtype=np.uint8).reshape(540, 960, 3)
    expected = pixels.tobytes()
    image, info = messages(pixels, 42.1, meta)
    pixels[:] = 0
    restored = deserialize_message(serialize_message(image), Image)
    assert bytes(restored.data) == expected
    assert restored.width == 960 and restored.height == 540 and restored.step == 2880
    assert restored.header == info.header


def make_recording(tmp_path, publish=None, frame_offsets=(0, 2, 4)):
    config = CameraConfig(width=160, height=90)
    meta = calibration(config, packet(config=config).transform.get_matrix())
    recorder = CameraRecorder(tmp_path, meta, publish=publish)
    for offset in frame_offsets:
        recorder.enqueue(packet(frame=100+offset, timestamp=5+offset*.05, config=config))
    recorder.close()
    with (tmp_path/'ground_truth/vehicle_states.jsonl').open('w') as stream:
        for i in range(max(frame_offsets)+1):
            stream.write(json.dumps({'frame': 100+i, 'timestamp': 5+i*.05,
                'T_map_from_base_link': np.eye(4).tolist()})+'\n')
    return recorder


def test_recording_keeps_original_frames_pairs_ego_and_detects_broken_png(tmp_path):
    seen = []
    recorder = make_recording(tmp_path, publish=lambda image, info: seen.append((image, info)))
    assert recorder.status()['saved'] == 3 and len(seen) == 3
    report = inspect_capture(tmp_path, minimum_duration=.15)
    assert report['integrity_verified'], report
    rows = read_jsonl(tmp_path/'front_camera/frames.jsonl')
    assert [r['frame'] for r in rows] == [100, 102, 104]
    png = tmp_path/'front_camera'/rows[0]['file']
    assert cv2.imread(str(png))[0, 0].tolist() == [11, 22, 133]
    png.write_bytes(b'broken')
    assert not inspect_capture(tmp_path, minimum_duration=.15)['checks']['all_pngs_decode_at_configured_size']


def test_wrong_frame_timestamp_cannot_pass_dataset_integrity(tmp_path):
    make_recording(tmp_path)
    path = tmp_path/'ground_truth/vehicle_states.jsonl'
    states = read_jsonl(path)
    states[2]['timestamp'] += .1
    path.write_text(''.join(json.dumps(s)+'\n' for s in states))
    assert not inspect_capture(tmp_path, minimum_duration=.15)['checks']['exact_frame_and_time_vehicle_pairing']


def test_initial_sensor_phase_offset_is_reported_and_later_missing_frame_fails(tmp_path):
    first = tmp_path/'startup'
    make_recording(first, frame_offsets=(0, 3, 5))
    report = inspect_capture(first, minimum_duration=.15)
    assert report['integrity_verified'] and report['startup_extra_world_tick']
    assert report['startup_interval_s'] == pytest.approx(.15)
    assert [r['timestamp'] for r in read_jsonl(first/'front_camera/frames.jsonl')] == pytest.approx([5., 5.15, 5.25])
    second = tmp_path/'gap_later'
    make_recording(second, frame_offsets=(0, 2, 5))
    report = inspect_capture(second, minimum_duration=.15)
    assert not report['integrity_verified'] and not report['checks']['capture_cadence']


def test_failed_disk_write_is_reported_and_not_success(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, 'imwrite', lambda *args: False)
    recorder = make_recording(tmp_path)
    assert recorder.status()['error'] and recorder.status()['saved'] == 0
    assert not inspect_capture(tmp_path, minimum_duration=.15)['integrity_verified']


@pytest.mark.parametrize('context_running', [False, True])
def test_shutdown_drains_frames_but_runtime_publish_error_is_not_hidden(tmp_path, context_running):
    from pp_control.front_camera import FrontCamera
    adapter = FrontCamera.__new__(FrontCamera)
    adapter.context = SimpleNamespace(ok=lambda: context_running)
    class BrokenPublisher:
        def publish(self, message):
            raise RuntimeError('publisher unavailable')
    adapter.image_pub = adapter.info_pub = BrokenPublisher()
    recorder = make_recording(tmp_path, publish=adapter.publish)
    if context_running:
        assert recorder.status()['error'] and recorder.status()['saved'] == 0
    else:
        assert recorder.status()['error'] is None and recorder.status()['saved'] == 3


def test_sensor_adapter_publishes_real_ros_messages_from_fake_sensor(tmp_path):
    """Actual DDS wiring; the sensor samples are synthetic, not rendered CARLA."""
    from pp_control.front_camera import FrontCamera
    class Blueprint:
        def __init__(self):
            self.attributes = {}
        def set_attribute(self, key, value):
            self.attributes[key] = value
    class Sensor:
        type_id = 'sensor.camera.rgb'
        def __init__(self, blueprint):
            self.attributes = dict(blueprint.attributes)
            self.callback = None
            self.destroyed = False
        def listen(self, callback):
            self.callback = callback
        def stop(self):
            self.callback = None
        def destroy(self):
            self.destroyed = True
    class World:
        def __init__(self):
            self.blueprint = Blueprint()
        def get_blueprint_library(self):
            return self
        def find(self, name):
            assert name == 'sensor.camera.rgb'
            return self.blueprint
        def spawn_actor(self, blueprint, transform, attach_to, attachment_type):
            assert attachment_type == carla.AttachmentType.Rigid
            self.sensor = Sensor(blueprint)
            return self.sensor
    rclpy.init()
    source, sink = Node('camera_adapter_test'), Node('camera_receiver_test')
    executor = SingleThreadedExecutor()
    executor.add_node(source)
    executor.add_node(sink)
    images, infos = [], []
    subscriptions = [sink.create_subscription(Image, '/sensors/front/image_raw', images.append, qos_profile_sensor_data),
                     sink.create_subscription(CameraInfo, '/sensors/front/camera_info', infos.append, qos_profile_sensor_data)]
    config, world = CameraConfig(width=160, height=90), World()
    camera = None
    try:
        camera = FrontCamera(source, world, SimpleNamespace(type_id='vehicle.test'), tmp_path, config, {'name': 'synthetic'})
        assert world.sensor.attributes['lens_k'] == '0.0'
        assert world.sensor.attributes['sensor_tick'] == '0.1'
        for i in range(15):
            end = time.monotonic()+.1
            snapshot = SimpleNamespace(frame=100+i*2, timestamp=SimpleNamespace(elapsed_seconds=5+i*.1))
            state = SimpleNamespace(get_velocity=lambda: carla.Vector3D(), get_transform=lambda: carla.Transform())
            camera.observe(snapshot, state)
            world.sensor.callback(packet(100+i*2, 5+i*.1, config))
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=.005)
        camera.close()
        assert world.sensor.destroyed
        assert images and infos
        assert images[-1].header.stamp.sec == 6
        assert images[-1].header == infos[-1].header
        assert bytes(images[-1].data[:3]) == bytes([11, 22, 133])
        assert inspect_capture(tmp_path, minimum_duration=1.)['integrity_verified']
    finally:
        if camera is not None:
            camera.close()
        executor.shutdown()
        source.destroy_node()
        sink.destroy_node()
        rclpy.shutdown()
