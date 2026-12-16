"""실제 CARLA/DDS 없이 초기화→두 tick→센서 drain의 자세 경계를 검증한다."""
import json
import math
import sys
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest

from test_live_recording import ROOT, rows, fake_node


def actor_state(frame):
    tf = NS(location=NS(x=10. + frame, y=20., z=.3),
            rotation=NS(roll=0., pitch=0., yaw=90.))
    return NS(get_transform=lambda: tf, get_velocity=lambda: NS(x=3., y=4., z=5.),
              get_angular_velocity=lambda: NS(x=10., y=20., z=30.),
              get_acceleration=lambda: NS(x=0., y=0., z=0.))


def test_pose_uses_snapshot_and_matches_published_message(tmp_path):
    from pbb_world.bridge import WorldBridge, stamp_seconds
    node, published = fake_node()
    node.ego = NS(id=7)
    node.clock_pub = node.create_publisher(None, '/clock', None)
    node.odom_pub = node.create_publisher(None, '/localization/odometry', None)
    captured = []
    node.recording = NS(on_odometry=captured.append)
    node.tracker = NS(locate=lambda x, y: (25., .2))
    state = actor_state(101)
    snap = NS(frame=101, timestamp=NS(elapsed_seconds=12.34567891234), find=lambda _: state)
    st, msg, yaw, route_s, cte = WorldBridge._publish_pose(node, snap)
    assert st is state and route_s == 25. and cte == .2
    assert msg is published['/localization/odometry'][0]
    assert msg.header.stamp == published['/clock'][0].clock
    assert msg.header.frame_id == 'map' and msg.child_frame_id == 'base_link'
    # 고정 CARLA 값의 손계산: y 반전, yaw=-90도, base 속도=(4,3,5).
    assert [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z] == [111., -20., .3]
    assert yaw == pytest.approx(-math.pi / 2)
    assert [msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w] == pytest.approx([0., 0., -math.sqrt(.5), math.sqrt(.5)])
    assert [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z] == pytest.approx([4., 3., 5.])
    assert [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z] == pytest.approx(
        [-math.radians(10), math.radians(20), -math.radians(30)])
    assert captured == [dict(stamp=stamp_seconds(msg.header.stamp), frame=101,
        x=msg.pose.pose.position.x, y=msg.pose.pose.position.y, z=msg.pose.pose.position.z, yaw=yaw,
        q=[msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w],
        vx=msg.twist.twist.linear.x, vy=msg.twist.twist.linear.y, vz=msg.twist.twist.linear.z,
        wz=msg.twist.twist.angular.z, route_s=25., cross_track=.2)]


def test_missing_initial_actor_never_creates_fake_pose():
    from pbb_world.bridge import WorldBridge
    node = NS(ego=NS(id=7))
    with pytest.raises(RuntimeError, match='ego snapshot missing at frame 101'):
        WorldBridge._publish_pose(node, NS(frame=101, find=lambda _: None))


@pytest.mark.parametrize('last_sensor_at_close', [False, True])
def test_setup_step_close_preserve_first_and_last_pose_coverage(monkeypatch, tmp_path, last_sensor_at_close):
    from pbb_world import bridge, live_recording
    node, published = fake_node()
    params = dict(project_dir=str(ROOT), seed=885, start_s=0., zone='', port=2200, host='unused',
                  weather='', record_sensors=True, horn_sound=False, director=False,
                  follow_camera=False, max_sim_s=0.)
    node.project, node.run_dir = ROOT, tmp_path
    node.actors, node.hooks = [], []
    node.closed, node.ticks, node.collisions = False, 0, 0
    node.command = node.command_wall = node.last_reason = None
    node.recording = node.telemetry = node.rig = None
    node.zone = ''
    node.get_parameter = lambda name: NS(value=params[name])
    logs = []
    node.get_logger = lambda: NS(info=logs.append, warning=lambda *_: None)
    node.create_subscription = lambda *_: None
    node.create_timer = lambda *a, **kw: None
    for name in ('_on_control', '_on_collision', '_publish_pose', '_is_night', 'publish_v2x', '_no_director_end', 'step', '_shutdown_stage'):
        setattr(node, name, MethodType(getattr(bridge.WorldBridge, name), node))

    class Lights(int):
        Position, LowBeam, Brake, LeftBlinker, RightBlinker = 1, 2, 4, 8, 16

    monkeypatch.setitem(sys.modules, 'carla', NS(Transform=lambda: None,
        MapLayer=NS(ParkedVehicles='parking'), CityObjectLabel=NS(Car=1, Truck=2, Bus=3, Motorcycle=4, Bicycle=5),
        VehicleControl=lambda **kw: kw, VehicleLightState=Lights))
    ego = NS(id=7, apply_control=lambda *_: None, set_light_state=lambda *_: None)
    ego.type_id = 'vehicle.lincoln.mkz_2020'
    ego.bounding_box = NS(extent=NS(x=2.45, y=1.07), location=NS(x=.01, y=.02), rotation=NS(yaw=5))
    traffic_light = NS(get_opendrive_id=lambda: '958', get_state=lambda: 'Green')
    world = NS(frame=99, rig=None, deferred=[], tick_calls=0)
    layers, disabled = [], []
    world.unload_map_layer = layers.append
    world.get_environment_objects = lambda label: [NS(id=label)] if world.frame == 99 or label == 2 else []
    world.enable_environment_objects = lambda ids, enabled: disabled.append((ids, enabled))
    world.get_actors = lambda: NS(filter=lambda kind: [] if kind == 'vehicle.*' else [traffic_light])
    world.set_weather = lambda *_: None
    world.get_weather = lambda: NS(sun_altitude_angle=50.)
    world.get_map = lambda: NS(name='Carla/Maps/Town10HD_Opt')
    world.get_blueprint_library = lambda: NS(find=lambda _: None)
    world.spawn_actor = lambda *a, **kw: NS(listen=lambda *_: None)
    world.apply_settings = lambda *_: None
    world.get_snapshot = lambda: NS(frame=world.frame,
        timestamp=NS(elapsed_seconds=world.frame * .05), find=lambda _: actor_state(world.frame))

    def emit(frame):
        sink, time = world.rig.sink, frame * .05
        sink.on_front(frame, time, np.full((540, 960, 3), frame, np.uint8))
        sink.on_rear(frame, time, np.full((360, 640, 3), frame, np.uint8))
        sink.on_lidar(frame, time, np.array([[frame, 1., 2., .5]], np.float32))
        sink.on_imu(frame, time, (1., 2., 3.), (.1, .2, .3))

    def tick(*_):
        world.frame += 1
        if world.rig is None:
            assert layers == ['parking'] and world.frame == 100
            return world.frame
        world.tick_calls += 1
        if last_sensor_at_close and world.frame == 103:
            world.deferred.append(world.frame)
        else:
            # 첫 tick의 센서가 자세보다 먼저 발행되는 기존 경계를 재현한다.
            emit(world.frame)
            if world.frame == 101:
                assert published['/localization/odometry'] == []
        return world.frame

    world.tick = tick

    class Rig:
        def __init__(self, world, ego, cfg, sink):
            assert '/clock' in published and '/localization/odometry' in published
            self.sink = sink
            self.workers = {name: NS(thread=NS(is_alive=lambda: False))
                            for name in ('front', 'rear', 'lidar', 'imu')}
            world.rig = self

        def stop(self):
            for frame in world.deferred:
                emit(frame)
            world.deferred.clear()

        def destroy(self, *, stop=True):
            if stop:
                self.stop()

        def status(self):
            return {name: {'count': 3, 'dropped': 0, 'error': None} for name in ('front', 'rear', 'lidar', 'imu')}

    original_recorder = live_recording.RecordingSink

    def fixture_recorder(*args, metadata, **kwargs):
        return original_recorder(*args, metadata=dict(metadata, test_fixture=True), **kwargs)

    monkeypatch.setattr(live_recording, 'RecordingSink', fixture_recorder)
    for name, replacement in dict(connect=lambda *_: None, prepare_world=lambda _: (world, 'original'),
        weather_from=lambda p: p,
        carla_transform_at=lambda *a: None, spawn_ego=lambda *a: ego,
        vehicle_geometry=lambda _: (2.8, 1., []), SensorRig=Rig,
        destroy_actors=lambda _: None).items():
        monkeypatch.setattr(bridge, name, replacement)

    bridge.WorldBridge._setup(node)
    ready = json.loads((tmp_path / 'ready.json').read_text())
    assert ready['seed'] == 885
    assert ready['map'] == 'Town10HD' and ready['server_map'] == 'Carla/Maps/Town10HD_Opt'
    assert ready['map_vehicles_before_unload'] == 5 and ready['unloaded_map_vehicles'] == 4
    assert ready['disabled_map_vehicles'] == 1 and disabled == [({2}, False)]
    assert len([line for line in logs if '4개' in line and '1개' in line]) == 1
    assert ready['ego_blueprint'] == ego.type_id
    assert ready['ego_box'] == dict(length_m=4.9, width_m=2.14, forward_m=.01, left_m=-.02,
                                    yaw_rad=-math.radians(5))
    assert world.tick_calls == 1
    assert len(published['/localization/odometry']) == 1
    assert published['/localization/odometry'][0].pose.pose.position.x == 111.
    node.step()
    node.step()
    assert world.tick_calls == 3               # 초기 자세 때문에 추가 tick을 만들지 않는다.
    bridge.WorldBridge.close(node)
    out = tmp_path / 'recording'
    poses, scans = rows(out, 'odometry'), rows(out, 'lidar')
    assert [r['frame'] for r in poses] == [101, 102, 103]
    assert [r['frame'] for r in scans] == [101, 102, 103]
    assert poses[0]['stamp'] == scans[0]['stamp'] == 5.05
    assert poses[-1]['stamp'] == scans[-1]['stamp'] == pytest.approx(5.15)
    assert all(poses[0]['stamp'] <= scan['stamp'] <= poses[-1]['stamp'] for scan in scans)
    # 이전 순서처럼 준비 자세가 빠지면 첫 라이다를 덮을 수 없는 반례다.
    assert scans[0]['stamp'] < poses[1]['stamp']
    for pose, message in zip(poses, published['/localization/odometry']):
        assert pose['stamp'] == bridge.stamp_seconds(message.header.stamp)
        assert pose['x'] == message.pose.pose.position.x
        assert pose['y'] == message.pose.pose.position.y
        assert pose['wz'] == message.twist.twist.angular.z
    assert all(rows(out, stream) for stream in ('front', 'rear', 'imu', 'v2x'))
    meta = json.loads((out / 'meta.json').read_text())
    assert all(meta[key] == ready[key] for key in ('map', 'server_map', 'unloaded_map_vehicles', 'disabled_map_vehicles'))
    assert meta['test_fixture'] and 'preparation tick' in meta['odometry_sampling']
    assert meta['recording']['complete_for_published_samples']
