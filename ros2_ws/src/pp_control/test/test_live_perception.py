"""Offline checks for live input conversion and ownership, without a CARLA server."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
from enum import IntFlag
from contextlib import nullcontext
import json
import queue

import numpy as np
import pytest

from pp_control import live_perception as live


def test_gtk_unsupported_visible_property_does_not_close_open_window(monkeypatch):
    def property_value(title, prop):
        return -1. if prop == live.cv2.WND_PROP_VISIBLE else 0.
    monkeypatch.setattr(live.cv2, 'getWindowProperty', property_value)
    check = live.WindowCloseCheck('test')
    assert property_value('test', live.cv2.WND_PROP_VISIBLE) < .5  # Old logic exits here.
    assert not check.closed()
    assert not check.closed()
    assert check.seen_open


def test_gtk_real_window_close_is_detected_after_open(monkeypatch):
    values = iter([0., 0., -1.])
    monkeypatch.setattr(live.cv2, 'getWindowProperty', lambda *args: next(values))
    check = live.WindowCloseCheck('test')
    assert not check.closed()
    assert not check.closed()
    assert check.closed()


@pytest.mark.parametrize('unknown', [-1., float('nan')])
def test_unknown_window_property_is_not_a_startup_close_event(monkeypatch, unknown):
    monkeypatch.setattr(live.cv2, 'getWindowProperty', lambda *args: unknown)
    check = live.WindowCloseCheck('test')
    assert not check.closed()
    assert not check.closed()


def test_destroyed_window_exception_is_detected_after_open(monkeypatch):
    query = Mock(side_effect=[0., live.cv2.error('window no longer exists')])
    monkeypatch.setattr(live.cv2, 'getWindowProperty', query)
    check = live.WindowCloseCheck('test')
    assert not check.closed()
    assert check.closed()


def test_main_keeps_processing_with_gtk_until_explicit_quit(tmp_path, monkeypatch):
    """Reproduce the observed one-frame exit through the actual application loop."""
    monkeypatch.setattr(live.sys, 'argv', ['live_perception', '--project-dir', str(tmp_path)])
    monkeypatch.setenv('DISPLAY', ':test')
    monkeypatch.setattr(live.socket, 'create_connection', lambda *a, **k: nullcontext())
    client = Mock()
    client.get_server_version.return_value = client.get_client_version.return_value = '0.9.16'
    client.get_world.return_value.get_map.return_value.name = 'Carla/Maps/Town10HD'
    monkeypatch.setitem(live.sys.modules, 'carla', NS(Client=lambda *a: client))
    monkeypatch.setattr(live, 'load_config', lambda path: {})
    detector = Mock()
    detector.render.side_effect = lambda bgr: (bgr.copy(), [[], []], None)
    monkeypatch.setattr(live, 'load_detector', lambda project: detector)
    scene = Mock()
    scene.close.return_value = []
    active_frames = []

    def start(config, weather, spawn_index, frames):
        active_frames.append(frames)
        frames.put(image_fixture())

    scene.start.side_effect = start
    monkeypatch.setattr(live, 'LiveScene', lambda *a: scene)
    for name in ('namedWindow', 'resizeWindow', 'imshow', 'destroyAllWindows'):
        monkeypatch.setattr(live.cv2, name, Mock())
    monkeypatch.setattr(live.cv2, 'getWindowProperty',
                        lambda title, prop: -1. if prop == live.cv2.WND_PROP_VISIBLE else 0.)
    key_calls = []

    def wait_key(delay):
        key_calls.append(delay)
        if len(key_calls) == 1:
            image = image_fixture()
            image.frame, image.timestamp = 124, 6.25
            active_frames[0].put(image)
            return -1
        return ord('q')

    monkeypatch.setattr(live.cv2, 'waitKey', wait_key)
    assert live.main() == 0
    output = next((tmp_path / 'runs').glob('live_perception_*'))
    result = json.loads((output / 'session.json').read_text())
    records = [json.loads(line) for line in (output / 'detections.jsonl').read_text().splitlines()]
    assert result['status'] == 'CLOSED'
    assert result['processed_frames'] == 2
    assert result['exit_reason'] == 'quit_key'
    assert [r['frame'] for r in records] == [123, 124]
    scene.close.assert_called_once()


def image_fixture():
    data = np.zeros((540, 960, 4), np.uint8)
    data[0, 0] = [5, 17, 93, 255]
    return NS(width=960, height=540, frame=123, timestamp=6.15, raw_data=bytearray(data.tobytes()))


def test_bgra_becomes_owned_bgr_without_red_blue_swap():
    image = image_fixture()
    bgr = live.bgr_image(image)
    assert bgr.shape == (540, 960, 3)
    assert bgr[0, 0].tolist() == [5, 17, 93]
    image.raw_data[0] = 200
    assert bgr[0, 0, 0] == 5
    assert bgr.flags.c_contiguous


def test_rejects_corrupted_camera_payload():
    image = image_fixture()
    image.raw_data = image.raw_data[:-1]
    with pytest.raises(ValueError, match='길이'):
        live.bgr_image(image)


def test_backlog_discards_old_frames_and_waits_without_duplicates():
    frames = live.LatestFrame()
    for value in (10, 11, 12):
        frames.put(value)
    assert frames.get()[0] == 12
    assert (frames.received, frames.replaced) == (3, 2)
    with pytest.raises(queue.Empty):
        frames.get(timeout=0)


def test_record_keeps_sensor_time_and_image_coordinates():
    detector = Mock()
    points = np.array([[301, 500], [302, 501]], dtype=np.int32)
    detector.render.side_effect = lambda bgr: (bgr.copy(), [[points], []], None)
    bgr, overlay, record = live.process_image(detector, image_fixture(), live.time.monotonic())
    assert record['frame'] == 123 and record['sensor_timestamp_sim_s'] == 6.15
    assert record['left_segments_px'] == [[[301, 500], [302, 501]]]
    assert record['right_segments_px'] == []
    assert record['coordinate_system'] == 'image_pixels_x_right_y_down'
    canvas = live.display_frame(bgr, overlay, record, stale=True)
    assert canvas.shape == (600, 1920, 3)


def scene_fixture():
    class Lights(IntFlag):
        Position = 1
        LowBeam = 2
        Brake = 4

    world = Mock(spec=['get_settings', 'get_actors', 'get_map', 'get_blueprint_library',
                       'try_spawn_actor', 'spawn_actor', 'get_weather', 'set_weather', 'get_spectator'])
    world.get_settings.return_value = NS(synchronous_mode=False, no_rendering_mode=False)
    world.get_actors.return_value.filter.return_value = []
    road = world.get_map.return_value
    road.name = '/Game/Carla/Maps/Town10HD'
    road.get_waypoint_xodr.return_value.transform = NS(location=NS(x=1., y=2., z=.1), rotation=NS(yaw=30.))
    carla = NS(Location=lambda **kw: NS(**kw), Rotation=lambda **kw: NS(**kw),
               Transform=lambda location, rotation: NS(location=location, rotation=rotation),
               VehicleControl=lambda **kw: NS(**kw),
               VehicleLightState=Lights,
               WeatherParameters=Mock(ClearNoon=object()), AttachmentType=NS(Rigid=object()))
    config = dict(width=960, height=540, fov_deg=90., fps=10., x_m=1.6, z_m=1.7, pitch_deg=0.)
    return live.LiveScene(world, carla), world, config


@pytest.mark.parametrize('sync,rendering', [(True, True), (False, False)])
def test_unsuitable_world_is_not_modified(sync, rendering):
    scene, world, config = scene_fixture()
    world.get_settings.return_value = NS(synchronous_mode=sync, no_rendering_mode=not rendering)
    with pytest.raises(RuntimeError, match='비동기'):
        scene.start(config, 'day', None, live.LatestFrame())
    assert scene.close() == []
    world.try_spawn_actor.assert_not_called()
    world.set_weather.assert_not_called()


def test_foreign_actors_are_not_reused_or_deleted():
    scene, world, config = scene_fixture()
    foreign = Mock()
    world.get_actors.return_value.filter.return_value = [foreign]
    with pytest.raises(RuntimeError, match='이미'):
        scene.start(config, 'day', None, live.LatestFrame())
    scene.close()
    foreign.destroy.assert_not_called()
    world.try_spawn_actor.assert_not_called()


def test_parked_vehicle_and_sensor_cleanup_preserve_map():
    scene, world, config = scene_fixture()
    scene.start(config, 'day', None, live.LatestFrame())
    vehicle, sensor = scene.vehicle, scene.sensor
    control = vehicle.apply_control.call_args.args[0]
    assert control.throttle == 0 and control.brake == 1 and control.hand_brake
    vehicle.set_autopilot.assert_called_once_with(False)
    assert int(vehicle.set_light_state.call_args.args[0]) == 7
    assert scene.close() == []
    sensor.stop.assert_called_once()
    sensor.destroy.assert_called_once()
    vehicle.destroy.assert_called_once()
    assert world.set_weather.call_count == 2
    assert scene.close() == []
    vehicle.destroy.assert_called_once()
    # World spec has no reload/load_world, tick, or apply_settings API.


def test_failed_sensor_listen_cleans_up_partial_creation():
    scene, world, config = scene_fixture()
    world.spawn_actor.return_value.listen.side_effect = RuntimeError('sensor startup failed')
    with pytest.raises(RuntimeError, match='sensor startup failed'):
        scene.start(config, 'day', None, live.LatestFrame())
    vehicle, sensor = scene.vehicle, scene.sensor
    assert scene.close() == []
    vehicle.destroy.assert_called_once()
    sensor.destroy.assert_called_once()
