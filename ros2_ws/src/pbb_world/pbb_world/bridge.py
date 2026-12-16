"""CARLA 연결 노드: 동기 tick, 센서 4종·odometry·clock 발행, /control 적용, telemetry 기록.

위치·자세·속도는 CARLA 정답값(발표에 명시). 다른 액터 정답은 내보내지 않는다.
신호 상태만 예외로 /v2x/traffic_lights로 발행한다.
실행: python -m pbb_world.bridge --ros-args -p port:=2100 -p project_dir:=... (기록 폴더는 PBB_RUN_DIR)
"""
import csv
import json
import math
import os
import secrets
import signal
import time
from array import array
from pathlib import Path

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import Image, CameraInfo, Imu, PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from builtin_interfaces.msg import Time
from pp_interfaces.msg import Control, TrafficLightState

from .command import validate_command
from .convert import pose_to_map, velocity_to_base, angular_z_to_ros, yaw_to_map, optical_pose
from .horn import Horn
from .route_geometry import load_route, RouteTracker
from .sync_log import SyncLog
from .sensors import SensorRig, load_sensor_config, camera_matrix
from .world_setup import (connect, prepare_world, clear_parked_map_vehicles, weather_from, carla_transform_at, spawn_ego,
                          vehicle_geometry, destroy_actors)


def stamp(sec_float):
    sec, ns = divmod(round(sec_float * 1e9), 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(ns))


def stamp_seconds(msg_stamp):
    return msg_stamp.sec + msg_stamp.nanosec * 1e-9


def image_msg(bgr, sim_time, frame_id):
    msg = Image()
    msg.header.stamp, msg.header.frame_id = stamp(sim_time), frame_id
    msg.height, msg.width = bgr.shape[:2]
    msg.encoding, msg.is_bigendian, msg.step = 'bgr8', 0, msg.width * 3
    data = array('B')
    data.frombytes(bgr.tobytes())   # 빠른 복사
    msg.data = data
    return msg


def cloud_msg(pts, sim_time):
    msg = PointCloud2()
    msg.header.stamp, msg.header.frame_id = stamp(sim_time), 'base_link'
    msg.height, msg.width = 1, len(pts)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate(('x', 'y', 'z', 'intensity'))]
    msg.is_bigendian, msg.point_step = False, 16
    msg.row_step, msg.is_dense = 16 * len(pts), True
    data = array('B')
    data.frombytes(pts.astype('float32').tobytes())
    msg.data = data
    return msg


def optical_tf(cfg, child):
    """base_link -> 카메라 광학 좌표 고정 변환 메시지."""
    xyz, q = optical_pose(cfg)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'base_link', child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
    return t


class RosSink:
    """센서 자료를 ROS 토픽으로 발행. 전방 영상은 발행 전에 덧칠(front_filter)할 수 있다."""
    def __init__(self, node, cfg, recorder=None):
        self.node = node
        self.recorder = recorder
        self.front_cfg, self.rear_cfg = cfg['front_camera'], cfg['rear_camera']
        self.front_pub = node.create_publisher(Image, '/sensors/front/image_raw', qos_profile_sensor_data)
        self.info_pub = node.create_publisher(CameraInfo, '/sensors/front/camera_info', qos_profile_sensor_data)
        self.rear_pub = node.create_publisher(Image, '/sensors/rear/image_raw', qos_profile_sensor_data)
        self.lidar_pub = node.create_publisher(PointCloud2, '/sensors/lidar/points', qos_profile_sensor_data)
        self.imu_pub = node.create_publisher(Imu, '/sensors/imu', qos_profile_sensor_data)
        self.front_filter = None
        self.front_last = None
        k = camera_matrix(self.front_cfg)
        self.info = CameraInfo()
        self.info.height, self.info.width = self.front_cfg['height'], self.front_cfg['width']
        self.info.distortion_model = 'plumb_bob'
        self.info.d = [0.0] * 5
        self.info.k = [float(v) for v in k]
        self.info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.info.p = [k[0], 0.0, k[2], 0.0, 0.0, k[4], k[5], 0.0, 0.0, 0.0, 1.0, 0.0]

    def ok(self):
        return self.node.context.ok()

    def on_front(self, frame, sim_time, bgr):
        # 센서 큐에서 꺼낸 시각. bridge_sync.csv와 같은 단조 시계, 영상별 CARLA 프레임·시각.
        received = time.monotonic()
        folder = getattr(self.node, 'run_dir', None)
        trace = None

        def mark(stage, when, elapsed_ms=''):
            nonlocal trace
            if folder is None or getattr(self, '_front_log_failed', False):
                return
            try:
                if trace is None:
                    trace = (folder / 'bridge_front.csv').open('a', buffering=1)
                    if trace.tell() == 0:
                        trace.write('wall_time,frame,sim_time,stage,elapsed_ms\n')
                trace.write(f'{when:.6f},{frame},{sim_time:.9f},{stage},{elapsed_ms}\n')
            except OSError as exc:
                self._front_log_failed = True
                print(f'전방 영상 기록 중단: {exc}', flush=True)

        try:
            mark('received', received)
            front_filter = self.front_filter
            if front_filter is not None:
                mark('filter_begin', time.monotonic())
                start = time.monotonic()
                bgr = front_filter(bgr, sim_time)
                end = time.monotonic()
                mark('filter_end', end, f'{(end-start)*1000:.4f}')
            else:
                mark('unfiltered', time.monotonic(), 0)
            self.front_last = sim_time
            if not self.ok():
                mark('context_closed', time.monotonic())
                return
            msg = image_msg(bgr, sim_time, self.front_cfg['frame_id'])
            self.info.header = msg.header
            mark('publish_begin', time.monotonic())
            start = time.monotonic()
            self.front_pub.publish(msg)
            end = time.monotonic()
            mark('publish_end', end, f'{(end-start)*1000:.4f}')
            self.info_pub.publish(self.info)
            if self.recorder is not None:
                mark('record_begin', time.monotonic())
                self.recorder.on_front(frame, stamp_seconds(msg.header.stamp), bgr)
            mark('done', time.monotonic())
        except Exception:
            mark('error', time.monotonic())
            raise
        finally:
            if trace is not None:
                try:
                    trace.close()
                except OSError:
                    pass

    def on_rear(self, frame, sim_time, bgr):
        if self.ok():
            msg = image_msg(bgr, sim_time, self.rear_cfg['frame_id'])
            self.rear_pub.publish(msg)
            if self.recorder is not None:
                self.recorder.on_rear(frame, stamp_seconds(msg.header.stamp), bgr)

    def on_lidar(self, frame, sim_time, pts):
        if self.ok():
            msg = cloud_msg(pts, sim_time)
            self.lidar_pub.publish(msg)
            if self.recorder is not None:
                self.recorder.on_lidar(frame, stamp_seconds(msg.header.stamp), pts)

    def on_imu(self, frame, sim_time, accel, gyro):
        if not self.ok():
            return
        m = Imu()
        m.header.stamp, m.header.frame_id = stamp(sim_time), 'base_link'
        m.orientation_covariance[0] = -1.0   # 자세 없음
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = gyro
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = accel
        self.imu_pub.publish(m)
        if self.recorder is not None:
            self.recorder.on_imu(frame, stamp_seconds(m.header.stamp), accel, gyro)


TELEMETRY_FIELDS = ['sim_time', 'wall_time', 'x', 'y', 'yaw', 'speed_mps', 'throttle', 'brake', 'steer',
                    'hazard_lights', 'horn', 'horn_sound', 'collisions', 'route_s', 'cross_track_m',
                    'reason', 'zone', 'command_id', 'source_plan_id', 'yaw_rate', 'accel_x', 'accel_y',
                    'turn_signal']


def ego_lights(L, night, brake, hazard, signal):
    lights = L.Position
    if night:
        lights |= L.LowBeam
    if brake > .05:
        lights |= L.Brake
    if hazard:
        lights |= L.LeftBlinker | L.RightBlinker
    elif signal == Control.TURN_LEFT:
        lights |= L.LeftBlinker
    elif signal == Control.TURN_RIGHT:
        lights |= L.RightBlinker
    return lights


class WorldBridge(Node):
    def __init__(self):
        super().__init__('pbb_world_bridge')
        for name, value in [('host', '127.0.0.1'), ('port', 2100), ('project_dir', os.getcwd()),
                            ('start_s', 0.0), ('zone', ''), ('director', True),
                            ('follow_camera', True), ('horn_sound', True), ('weather', ''),
                            ('record_sensors', False), ('seed', -1), ('background_traffic', True),
                            ('max_sim_s', 0.0)]:
            self.declare_parameter(name, value)
        p = lambda n: self.get_parameter(n).value
        self.project = Path(p('project_dir'))
        run_dir = os.environ.get('PBB_RUN_DIR', '')
        if not run_dir:
            raise ValueError('PBB_RUN_DIR 환경변수가 필요함')
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.actors, self.rig, self.world, self.original = [], None, None, None
        self.hooks = []
        self.command, self.command_wall = None, None
        self.collisions = 0
        self.zone = ''
        self.last_reason = None
        self.ticks = 0
        self.closed = False
        self.telemetry = None
        self.recording = None
        try:
            self._setup()
        except BaseException:
            self.close()
            raise

    def _setup(self):
        p = lambda n: self.get_parameter(n).value
        import carla
        self.carla = carla
        self.seed = p('seed') if p('seed') >= 0 else secrets.randbits(31)
        self.choices = {}
        traffic = p('director') and p('background_traffic')
        self.sync_log = SyncLog(self.run_dir if traffic else None)
        self.last_lights = None
        self.last_view = None
        self.route = load_route(self.project / 'config/route.json')
        self.scenario = json.loads((self.project / 'config/scenario.json').read_text())
        self.sensor_cfg = load_sensor_config(self.project / 'config/sensors.json')
        self.tracker = RouteTracker(self.route['points'])
        client = connect(p('port'), p('host'))
        self.client = client
        self.world, self.original = prepare_world(client)
        if self.world.get_actors().filter('vehicle.*'):
            raise RuntimeError('세계에 이미 차가 있음. 전용 서버가 필요함')
        parking = clear_parked_map_vehicles(self.world)
        server_map = self.world.get_map().name
        self.get_logger().info(f"{server_map} 주차 차 층에서 제거 {parking['unloaded_map_vehicles']}개, "
                               f"남은 지도 정적 차량 끔 {parking['disabled_map_vehicles']}개")
        # 시작 위치: zone 이름이 있으면 그 구간 앞
        start_s = float(p('start_s'))
        if p('zone'):
            z = [z for z in self.scenario['zones'] if z['name'] == p('zone')]
            if not z:
                raise ValueError('없는 구간: ' + p('zone'))
            start_s = max(0.0, z[0]['s_start'] - self.scenario.get('zone_start_offset_m', 40))
        self.start_s = start_s
        self.tracker.reset_to_s(start_s)
        preset = self.scenario['weather_presets']
        if p('weather'):
            self.world.set_weather(weather_from(preset[p('weather')]))
        else:
            # 시작 위치에 맞는 날씨 (연출기가 이후 바꿈)
            current = self.scenario['weather'][0]['preset']
            for w in self.scenario['weather']:
                if w['at_s'] <= start_s:
                    current = w['preset']
            self.world.set_weather(weather_from(preset[current]))
        x, y, yaw, raw = self.tracker.point_at(start_s)
        self.ego = spawn_ego(self.world, carla_transform_at((x, y, yaw), raw['z']))
        self.actors.append(self.ego)
        self.ego.apply_control(carla.VehicleControl(brake=1.0))
        bp = self.world.get_blueprint_library().find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.ego)
        self.actors.append(self.collision_sensor)
        self.collision_log = []
        self.collision_sensor.listen(self._on_collision)
        if p('record_sensors'):
            from .live_recording import RecordingSink
            self.recording = RecordingSink(self.run_dir / 'recording', self.sensor_cfg, self.route,
                metadata={'map': self.route['map'], 'server_map': server_map, **parking,
                          'start_s': start_s, 'zone': p('zone'),
                          'source_run_dir': str(self.run_dir), 'configuration_snapshot': '../config',
                          'odometry_sampling': 'published CARLA snapshot at preparation tick and each control tick; no synthetic or interpolated pose rows'})
        # 준비 tick도 센서가 발행된다. 같은 tick의 실제 자세를 발행·기록할 준비를 먼저 한다.
        self.clock_pub = self.create_publisher(ClockMsg, '/clock', 10)
        self.odom_pub = self.create_publisher(Odometry, '/localization/odometry', 10)
        self.sink = RosSink(self, self.sensor_cfg, self.recording)
        self.rig = SensorRig(self.world, self.ego, self.sensor_cfg, self.sink)
        self.world.tick()
        self._publish_pose(self.world.get_snapshot())
        self.wheelbase, self.max_steer, self.steer_curve = vehicle_geometry(self.ego)
        # 발행·구독
        self.create_subscription(Control, '/control', self._on_control, 10)
        tf_pub = self.create_publisher(TFMessage, '/tf_static',
                                       QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        tf_pub.publish(TFMessage(transforms=[
            optical_tf(self.sensor_cfg['front_camera'], self.sensor_cfg['front_camera']['frame_id']),
            optical_tf(self.sensor_cfg['rear_camera'], self.sensor_cfg['rear_camera']['frame_id'])]))
        self.tf_pub = tf_pub
        # 신호 정보 통신(V2I, 예외): 경로 위 신호 상태만 10Hz
        self.v2x_pub = self.create_publisher(TrafficLightState, '/v2x/traffic_lights', 10)
        self.lights = json.loads((self.project / 'config/traffic_lights.json').read_text())['lights']
        ids = [l['opendrive_id'] for l in self.lights]
        self.v2x_lights = [(str(tl.get_opendrive_id()), tl) for tl in self.world.get_actors().filter('traffic.traffic_light')
                           if str(tl.get_opendrive_id()) in ids]
        self.horn = Horn(self.run_dir, enabled=p('horn_sound'))
        self.telemetry_file = (self.run_dir / 'telemetry.csv').open('w', newline='')
        self.telemetry = csv.DictWriter(self.telemetry_file, fieldnames=TELEMETRY_FIELDS)
        self.telemetry.writeheader()
        # 연출기 (W3)
        if p('director'):
            from .director import Director
            if traffic:
                # 전용 TM 생성 전에 공유 클라이언트의 일시적인 RPC 지연 여유를 둔다.
                client.set_timeout(30.0)
            self.hooks.append(Director(self, self.run_dir, start_s))
        self.prev_speed_vec = None
        self.route_stop_since = None
        box = self.ego.bounding_box
        ready = {'seed': self.seed, 'choices': self.choices,
                 'map': self.route['map'], 'server_map': server_map, 'start_s': start_s, 'zone': p('zone'),
                 'ego_blueprint': self.ego.type_id,
                 'ego_box': {'length_m': 2 * box.extent.x, 'width_m': 2 * box.extent.y,
                             'forward_m': box.location.x, 'left_m': -box.location.y,
                             'yaw_rad': -math.radians(box.rotation.yaw)},
                 'wheelbase_m': self.wheelbase, 'max_steer_angle_rad': self.max_steer,
                 'steering_curve_kmh': self.steer_curve, 'position_source': 'CARLA 정답(odometry)',
                 'horn_player': self.horn.player, 'ego_id': self.ego.id,
                 'director': bool(p('director')),
                 'record_sensors': bool(p('record_sensors')),
                 'recording_dir': str(self.recording.out) if self.recording is not None else None,
                 **parking}
        tmp = self.run_dir / 'ready.json.tmp'
        tmp.write_text(json.dumps(ready, indent=1, ensure_ascii=False))
        tmp.replace(self.run_dir / 'ready.json')
        self.get_logger().info(f'준비 끝: 시작 s={start_s:.0f}m, 제어 명령 올 때까지 제동')
        self.timer = self.create_timer(0.05, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _on_collision(self, event):
        self.collisions += 1
        other = event.other_actor
        self.collision_log.append({'frame': event.frame, 'stamp': event.timestamp,
                                   'other': other.type_id if other else '?',
                                   'other_id': other.id if other else None,
                                   'other_role': other.attributes.get('role_name', '') if other else ''})

    def _on_control(self, msg):
        # 더 오래된 명령이 늦게 오면 무시
        if self.command is not None:
            old = self.command.header.stamp
            if (msg.header.stamp.sec, msg.header.stamp.nanosec) < (old.sec, old.nanosec):
                return
        self.command, self.command_wall = msg, time.monotonic()

    def _is_night(self):
        return self.world.get_weather().sun_altitude_angle < 10.0

    def _publish_pose(self, snap):
        """이 snapshot의 실제 ego 자세를 발행하고 같은 메시지 값을 기록한다."""
        st = snap.find(self.ego.id)
        if st is None:
            raise RuntimeError(f'ego snapshot missing at frame {snap.frame}')
        tf, vel = st.get_transform(), st.get_velocity()
        now = stamp(snap.timestamp.elapsed_seconds)
        self.clock_pub.publish(ClockMsg(clock=now))
        (mx, my, mz), q = pose_to_map(tf.location.x, tf.location.y, tf.location.z,
                                      tf.rotation.roll, tf.rotation.pitch, tf.rotation.yaw)
        myaw = yaw_to_map(tf.rotation.yaw)
        bvx, bvy, bvz = velocity_to_base(vel.x, vel.y, vel.z, myaw)
        av = st.get_angular_velocity()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = now, 'map', 'base_link'
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = mx, my, mz
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = bvx, bvy, bvz
        odom.twist.twist.angular.x = -math.radians(av.x)
        odom.twist.twist.angular.y = math.radians(av.y)
        odom.twist.twist.angular.z = angular_z_to_ros(av.z)
        self.odom_pub.publish(odom)
        s, cte = self.tracker.locate(mx, my)
        if self.recording is not None:
            self.recording.on_odometry({'stamp': stamp_seconds(odom.header.stamp), 'frame': snap.frame,
                'x': mx, 'y': my, 'z': mz, 'yaw': myaw, 'q': list(q),
                'vx': bvx, 'vy': bvy, 'vz': bvz, 'wz': odom.twist.twist.angular.z,
                'route_s': s, 'cross_track': cte})
        return st, odom, myaw, s, cte

    def step(self):
        if self.closed:
            return
        carla = self.carla
        self.sync_log.mark(self.ticks + 1, 'frame', '', 'begin')
        snap = self.world.get_snapshot()
        st = snap.find(self.ego.id)
        vel = st.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        sim = snap.timestamp.elapsed_seconds
        reason = validate_command(self.command, sim, self.command_wall, time.monotonic(), speed)
        cmd = self.command
        signal = Control.TURN_NONE
        if reason:
            throttle, brake, steer, hand = 0.0, 1.0, 0.0, False
            hazard = horn = False
        else:
            throttle, brake, steer, hand = cmd.throttle, cmd.brake, cmd.steer, cmd.hand_brake
            hazard, horn = bool(cmd.hazard_lights), bool(cmd.horn)
            if not hazard and cmd.turn_signal in (Control.TURN_LEFT, Control.TURN_RIGHT):
                signal = cmd.turn_signal
            reason = cmd.reason or 'ok'
            if cmd.emergency_stop:
                throttle, brake = 0.0, 1.0
        self.ego.apply_control(carla.VehicleControl(throttle=float(throttle), brake=float(brake),
                                                    steer=float(steer), hand_brake=bool(hand)))
        L = carla.VehicleLightState
        lights = ego_lights(L, self._is_night(), brake, hazard, signal)
        if lights != self.last_lights:
            self.ego.set_light_state(L(lights))
            self.last_lights = lights
        horn_sound = self.horn.honk(horn)
        # 연출기: tick 전 준비
        for h in self.hooks:
            h.before_tick(sim)
        frame = self.sync_log.call(self.ticks + 1, 'world.tick', '', self.world.tick, 10.0)
        snap = self.world.get_snapshot()
        if snap.frame != frame:
            self.get_logger().warning('프레임 불일치')
        st, odom, myaw, s, cte = self._publish_pose(snap)
        tf, vel = st.get_transform(), st.get_velocity()
        sim = snap.timestamp.elapsed_seconds
        now = odom.header.stamp
        mx, my = odom.pose.pose.position.x, odom.pose.pose.position.y
        av = st.get_angular_velocity()
        speed = math.hypot(vel.x, vel.y)
        if self.ticks % 2 == 0:
            self.publish_v2x(now)
        for h in self.hooks:
            h.after_tick(sim, snap, st, s, speed)
        if not self.get_parameter('director').value:
            self._no_director_end(sim, s, speed)
        loc = tf.location
        view = (loc.x, loc.y, loc.z, tf.rotation.yaw, tf.rotation.pitch)
        if self.get_parameter('follow_camera').value and view != self.last_view:
            fwd = tf.get_forward_vector()
            self.world.get_spectator().set_transform(carla.Transform(
                carla.Location(x=loc.x - fwd.x * 8, y=loc.y - fwd.y * 8, z=loc.z + 4.5),
                carla.Rotation(pitch=-18, yaw=tf.rotation.yaw)))
            self.last_view = view
        acc = st.get_acceleration()
        ax = math.cos(myaw) * acc.x + math.sin(myaw) * (-acc.y)
        ay = -math.sin(myaw) * acc.x + math.cos(myaw) * (-acc.y)
        self.telemetry.writerow({
            'sim_time': round(sim, 3), 'wall_time': round(time.monotonic(), 3),
            'x': round(mx, 3), 'y': round(my, 3), 'yaw': round(myaw, 4), 'speed_mps': round(speed, 3),
            'throttle': round(float(throttle), 3), 'brake': round(float(brake), 3), 'steer': round(float(steer), 4),
            'hazard_lights': int(hazard), 'turn_signal': signal, 'horn': int(horn), 'horn_sound': int(horn_sound),
            'collisions': self.collisions, 'route_s': round(s, 2), 'cross_track_m': round(cte, 3),
            'reason': reason, 'zone': self.zone,
            'command_id': cmd.command_id if cmd is not None else 0,
            'source_plan_id': cmd.source_plan_id if cmd is not None else 0,
            'yaw_rate': round(angular_z_to_ros(av.z), 4), 'accel_x': round(ax, 3), 'accel_y': round(ay, 3)})
        self.ticks += 1
        self.sync_log.mark(self.ticks, 'frame', '', 'end')
        if self.ticks % 20 == 0:
            self.telemetry_file.flush()
        if reason != self.last_reason:
            self.get_logger().info(f'제어 상태: {reason} ({speed * 3.6:.0f} km/h)')
            self.last_reason = reason
        max_sim = self.get_parameter('max_sim_s').value
        if max_sim and self.ticks * 0.05 >= max_sim:
            self.get_logger().info('최대 시간 도달, 종료')
            self.closed = True
            raise SystemExit(0)

    def _no_director_end(self, sim, s, speed):
        # 사건 없는 뼈대 검증도 종점에서 끝난다. 시나리오 합격과는 별개다.
        zone = self.get_parameter('zone').value
        zone_end = next((z['s_end'] for z in self.scenario['zones'] if z['name'] == zone), None)
        at_end = s >= self.tracker.length - 4 and speed < 0.2
        self.route_stop_since = (self.route_stop_since if self.route_stop_since is not None else sim) if at_end else None
        finished = self.route_stop_since is not None and sim - self.route_stop_since >= 3.0
        if finished or zone_end is not None and s >= zone_end:
            path = self.run_dir / 'run_end.json'
            if not path.exists():
                tmp = path.with_suffix('.json.tmp')
                tmp.write_text(json.dumps({'stamp': sim, 'ego_s': s,
                    'reason': 'zone_end' if zone_end is not None else 'route_end', 'zone': zone}))
                tmp.replace(path)

    def publish_v2x(self, now):
        S = TrafficLightState
        table = {'Red': S.RED, 'Yellow': S.YELLOW, 'Green': S.GREEN}
        for oid, tl in self.v2x_lights:
            m = TrafficLightState()
            m.header.stamp, m.header.frame_id = now, 'map'
            m.state = table.get(str(tl.get_state()), S.UNKNOWN)
            m.valid, m.relevant_to_ego, m.confidence = True, False, 1.0
            m.signal_id, m.source = oid, 'v2x'
            self.v2x_pub.publish(m)
            if self.recording is not None:
                state = {S.RED: 'RED', S.YELLOW: 'YELLOW', S.GREEN: 'GREEN'}.get(m.state, 'UNKNOWN')
                self.recording.on_v2x({'stamp': stamp_seconds(m.header.stamp), 'signal_id': m.signal_id,
                    'state': state, 'valid': m.valid, 'relevant_to_ego': m.relevant_to_ego,
                    'confidence': m.confidence, 'source': m.source})

    def _shutdown_stage(self, stage, error=None):
        entry = {'stage': stage, 'elapsed_s': round(time.monotonic() - self.shutdown_started, 3)}
        if error is not None:
            entry['error'] = f'{type(error).__name__}: {error}'
        self.shutdown_stages.append(entry)
        try:
            tmp = self.run_dir / 'bridge_shutdown.json.tmp'
            tmp.write_text(json.dumps({'stage': stage, 'stages': self.shutdown_stages}, indent=1) + '\n')
            tmp.replace(self.run_dir / 'bridge_shutdown.json')
        except OSError as exc:
            self.get_logger().warning(f'종료 단계 저장 실패: {exc}')

    def close(self):
        if getattr(self, '_cleanup_done', False):
            return
        self.closed = True
        self.shutdown_started, self.shutdown_stages = time.monotonic(), []
        self._shutdown_stage('started')
        # 원격 CARLA 정리가 지연돼도 로컬 기록/진단은 먼저 보존한다.
        if self.recording is not None:
            try:
                self.recording.checkpoint('bridge_shutdown_started')
            except OSError as exc:
                self._shutdown_stage('checkpoint_error', exc)
        if self.telemetry is not None:
            self.telemetry_file.close()
            self.telemetry = None
        try:
            (self.run_dir / 'collisions.json').write_text(json.dumps(getattr(self, 'collision_log', [])))
        except OSError as exc:
            self._shutdown_stage('collision_snapshot_error', exc)
        status = {}
        if self.rig is not None:
            self._shutdown_stage('sensor_stop_and_drain')
            try:
                self.rig.stop()
            except Exception as exc:
                self._shutdown_stage('sensor_stop_error', exc)
                status['shutdown'] = {'worker_alive': True, 'error': str(exc)}
            status.update(self.rig.status())
            for name, worker in self.rig.workers.items():
                status[name]['worker_alive'] = worker.thread.is_alive()
            try:
                (self.run_dir / 'sensor_status.json').write_text(json.dumps(status, indent=1))
            except OSError:
                pass
        if self.recording is not None:
            self._shutdown_stage('recording_drain')
            try:
                record_status = self.recording.close(sensor_status=status)
                if not record_status['complete_for_published_samples']:
                    self.get_logger().warning('센서 기록 누락/저장 오류: recording/recording_status.json 확인')
            except Exception as exc:
                self._shutdown_stage('recording_cleanup_error', exc)
                self.get_logger().warning(f'센서 기록 정리 실패: {exc}')
            self.recording = None
        self._shutdown_stage('local_record_cleanup_finished')
        for h in self.hooks:
            self._shutdown_stage('director_cleanup')
            try:
                h.close()
            except Exception as exc:
                self._shutdown_stage('director_cleanup_error', exc)
                self.get_logger().warning(f'연출기 정리 실패: {exc}')
        self.hooks = []
        if hasattr(self, 'sync_log'):
            self.sync_log.close()
        if hasattr(self, 'horn'):
            self.horn.close()
        if self.rig is not None:
            self._shutdown_stage('sensor_actor_cleanup')
            self.rig.destroy(stop=False)  # 앞에서 stop/drain과 완료 상태 기록을 끝냈다.
            self.rig = None
        self._shutdown_stage('ego_actor_cleanup')
        destroy_actors(self.actors)
        self.actors = []
        if self.world is not None and self.original is not None:
            try:
                self.world.apply_settings(self.original)
            except RuntimeError:
                pass
        try:
            (self.run_dir / 'collisions.json').write_text(json.dumps(getattr(self, 'collision_log', [])))
        except OSError:
            pass
        self._shutdown_stage('finished')
        self._cleanup_done = True


def _request_shutdown(signum, frame):
    # ROS context는 센서 drain을 마친 뒤 main finally에서 닫는다.
    raise KeyboardInterrupt


def main(args=None):
    previous = {sig: signal.signal(sig, _request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)}
    node = None
    try:
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
        node = WorldBridge()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if node is not None:
                node.close()
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    import faulthandler
    faulthandler.enable()  # SIGABRT 때 Python 스레드 위치도 bridge.log에 남긴다.
    main()
