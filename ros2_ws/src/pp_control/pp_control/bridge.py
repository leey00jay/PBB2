"""Minimal /control -> CARLA adapter; owns the synchronous simulation tick.

Odometry and the demo path use simulator truth explicitly for commissioning.
No perception result or traffic-light state is fabricated.
"""
import csv
import json
import math
import time
from pathlib import Path as FilePath

import carla
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from pp_interfaces.msg import Control, Planning
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rosgraph_msgs.msg import Clock as ClockMessage
from std_msgs.msg import String, Float32

from .core import seconds, validate_command
from .simulation_state import ground_distance, ground_speed, initialize_start_location, vehicle_sample
from .speed_trial import straight_opendrive, TARGET_MPS, LIMIT_MPS
from .town_route import build_town_route, RouteGeometry
from .lateral import validate_steering_curve


def stamp(value):
    sec, nanosec = divmod(round(value * 1_000_000_000), 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(nanosec))


def straight_route(road_map):
    """Find a spawn with at least 36 m of almost-straight, non-junction road."""
    for index, transform in enumerate(road_map.get_spawn_points()):
        waypoint = road_map.get_waypoint(transform.location)
        if waypoint is None or waypoint.is_junction or abs(transform.rotation.pitch) > 3:
            continue
        route = [waypoint]
        heading = waypoint.transform.rotation.yaw
        for _ in range(18):
            choices = route[-1].next(2.0)
            if len(choices) != 1 or choices[0].is_junction:
                break
            candidate = choices[0]
            change = (candidate.transform.rotation.yaw-heading+180) % 360 - 180
            if abs(change) > 6 or candidate.lane_id != waypoint.lane_id:
                break
            route.append(candidate)
        if len(route) == 19:
            yield index, transform, route


class CarlaBridge(Node):
    def __init__(self):
        super().__init__('pp_carla_control_bridge')
        for name, value in [('host', '127.0.0.1'), ('port', 2100),
                            ('map', 'Town10HD'), ('reload_map', False),
                            ('profile', 'low_speed'),
                            ('corner_speed_kmh', 0.0),
                            ('fixed_corner_speed', False), ('steering_limit_deg', 0.0),
                            ('camera_config', ''), ('capture_weather', 'day'),
                            ('output_dir', ''), ('follow_camera', True)]:
            self.declare_parameter(name, value)
        self.speed_trial = self.get_parameter('profile').value == 'speed60'
        self.capture = self.get_parameter('profile').value == 'camera_capture'
        self.town_trial = self.get_parameter('profile').value in ('town_route', 'planning_commands', 'camera_capture')
        self.front_camera = None
        self.route_geometry = None
        self.target_kmh = 0.0
        self.travelled = 0.0
        self.guard_latched = None
        self.vehicle = self.collision_sensor = self.world = None
        self.original_settings = self.original_weather = None
        self.log_file = None
        self.plan_log = None
        self.command = None
        self.command_received = None
        self.collisions = []
        self.last_reason = None
        self.phase = 'STARTING'
        self.ticks = 0
        output_dir = self.get_parameter('output_dir').value
        if not output_dir:
            raise ValueError('output_dir is required to keep evidence inside the project')
        self.output = FilePath(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        try:
            self.initialize_world()
        except Exception:
            self.close()
            raise

    def initialize_world(self):
        client = carla.Client(self.get_parameter('host').value,
                              self.get_parameter('port').value)
        client.set_timeout(20.0)
        self.client = client
        server_version = client.get_server_version()
        if server_version != client.get_client_version():
            raise RuntimeError(f'CARLA version mismatch: server={server_version}, '
                               f'client={client.get_client_version()}')
        world = client.get_world()
        map_name = self.get_parameter('map').value
        if self.speed_trial:
            if not self.get_parameter('reload_map').value:
                raise RuntimeError('Speed trial requires a dedicated server with reload_map enabled')
            if world.get_actors().filter('vehicle.*'):
                raise RuntimeError('Refusing to replace a world containing vehicles')
            opendrive = straight_opendrive()
            (self.output/'test_track.xodr').write_text(opendrive)
            client.set_timeout(90.0)
            world = client.generate_opendrive_world(opendrive,
                carla.OpendriveGenerationParameters(vertex_distance=2.0,
                    max_road_length=50.0, wall_height=1.0, additional_width=0.6,
                    smooth_junctions=True, enable_mesh_visibility=True))
            client.set_timeout(20.0)
            map_name = 'PP_Speed_Test_1000m'
        elif world.get_map().name.split('/')[-1] != map_name:
            if not self.get_parameter('reload_map').value:
                raise RuntimeError('Map differs; use a dedicated demo server or explicitly enable reload_map')
            client.set_timeout(90.0)
            world = client.load_world(map_name)
            client.set_timeout(20.0)
        self.world = world
        if world.get_actors().filter('vehicle.*'):
            raise RuntimeError('Demo requires an empty dedicated world; existing vehicles were not modified')
        self.original_settings = world.get_settings()
        self.original_weather = world.get_weather()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 5
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        if self.capture:
            weather_name = self.get_parameter('capture_weather').value
            if weather_name not in ('day', 'rain_night'):
                raise ValueError('capture_weather must be day or rain_night')
            if weather_name == 'rain_night':
                world.set_weather(carla.WeatherParameters(cloudiness=80., precipitation=60.,
                    precipitation_deposits=40., wetness=80., wind_intensity=20.,
                    sun_altitude_angle=-15., sun_azimuth_angle=0., fog_density=0.))
        blueprint = world.get_blueprint_library().find('vehicle.lincoln.mkz_2020')
        blueprint.set_attribute('role_name', 'pp_control_demo')
        if self.speed_trial or self.town_trial:
            road_map = world.get_map()
            route = build_town_route(road_map) if self.town_trial else [
                road_map.get_waypoint_xodr(1, -1, float(s)) for s in range(30, 931, 2)]
            if any(w is None for w in route):
                raise RuntimeError('Generated test road has no continuous 900 m driving lane')
            origin = route[0].transform
            spawn = carla.Transform(carla.Location(x=origin.location.x,
                y=origin.location.y, z=origin.location.z+.6), origin.rotation)
            candidates = [(0, spawn, route)]
        else:
            candidates = straight_route(world.get_map())
        for spawn_index, transform, route in candidates:
            actor = world.try_spawn_actor(blueprint, transform)
            if actor is not None:
                self.vehicle, self.route = actor, route
                break
        if self.vehicle is None:
            raise RuntimeError('No free test segment found; no driving started')
        self.vehicle.set_autopilot(False)
        self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
        sensor_bp = world.get_blueprint_library().find('sensor.other.collision')
        self.collision_sensor = world.spawn_actor(sensor_bp, carla.Transform(),
                                                  attach_to=self.vehicle)
        self.collision_sensor.listen(lambda event: self.collisions.append(event.frame))
        self.start_location, initial_frame = initialize_start_location(
            world, self.vehicle.id, transform.location)
        self.last_location = self.start_location
        if self.town_trial:
            self.route_geometry = RouteGeometry([(w.transform.location.x, -w.transform.location.y) for w in self.route],
                corner_speed_kmh=self.get_parameter('corner_speed_kmh').value,
                fixed_corner_speed=self.get_parameter('fixed_corner_speed').value)
            self.route_position = self.route_geometry.locate(self.start_location.x, -self.start_location.y)
            (self.output/'route.json').write_text(json.dumps({
                'frame': 'ROS map (CARLA x, -y)', 'source': 'Town10HD map waypoints',
                'corner_speed_kmh': self.route_geometry.corner_speed_kmh,
                'speed_policy': ('fixed_corner_with_steering_experiment' if self.route_geometry.fixed_corner_speed else
                                 'curvature_based_with_corner_cap' if self.route_geometry.corner_speed_kmh else 'curvature_based'),
                'points': [{'x': p[0], 'y': p[1], 's_m': s, 'target_limit_kmh': v*3.6,
                            'curvature_1pm': k, 'road_id': w.road_id, 'lane_id': w.lane_id}
                           for p, s, v, k, w in zip(self.route_geometry.points,
                               self.route_geometry.s, self.route_geometry.speeds,
                               self.route_geometry.curvatures, self.route)]}, indent=2))
        self.clock_pub = self.create_publisher(ClockMessage, '/clock', 10)
        self.odom_pub = self.create_publisher(Odometry, '/localization/odometry', 1)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.route_pub = self.create_publisher(Path, '/demo/reference_path', qos)
        self.control_sub = self.create_subscription(Control, '/control', self.receive_control, 1)
        self.phase_sub = self.create_subscription(String, '/demo/phase', self.receive_phase, 1)
        self.target_sub = self.create_subscription(Float32, '/demo/target_speed_kmh', self.receive_target, 1)
        if self.get_parameter('profile').value == 'planning_commands':
            self.plan_log = (self.output/'planning.jsonl').open('w')
            self.planning_sub = self.create_subscription(Planning, '/planning', self.record_plan, 10)
        self.log_file = (self.output/'telemetry.csv').open('w', newline='')
        self.writer = csv.DictWriter(self.log_file, fieldnames=[
            'sim_time', 'wall_time', 'phase', 'speed_mps', 'distance_m',
            'throttle', 'brake', 'steer', 'reason', 'collisions',
            'carla_x_m', 'carla_y_m', 'carla_z_m', 'speed_kmh', 'target_kmh', 'cross_track_m',
            'route_progress_m', 'route_remaining_m', 'route_curvature_1pm',
            'source_plan_id', 'hazard_lights'])
        self.writer.writeheader()
        physics = self.vehicle.get_physics_control()
        wheels = physics.wheels
        steering_curve = [[p.x, p.y] for p in physics.steering_curve]
        if self.town_trial:
            validate_steering_curve(steering_curve)
        if len(wheels) >= 4:
            front = [(getattr(wheels[0].position, a)+getattr(wheels[1].position, a))/2 for a in ('x','y','z')]
            rear = [(getattr(wheels[2].position, a)+getattr(wheels[3].position, a))/2 for a in ('x','y','z')]
            wheelbase = math.dist(front, rear)/100.0
            max_steer = math.radians(max(w.max_steer_angle for w in wheels))
        else:
            wheelbase, max_steer = 2.8, 0.7
        if not 1.0 < wheelbase < 5.0 or not 0.1 < max_steer < 1.6:
            raise RuntimeError('Unexpected vehicle steering geometry; calibration required')
        if self.capture:
            from .camera_data import CameraConfig
            from .front_camera import FrontCamera
            config = CameraConfig.load(self.get_parameter('camera_config').value)
            weather = world.get_weather()
            weather_record = {'name': self.get_parameter('capture_weather').value,
                'parameters': {name: getattr(weather, name) for name in (
                    'cloudiness', 'precipitation', 'precipitation_deposits', 'wetness',
                    'wind_intensity', 'sun_altitude_angle', 'sun_azimuth_angle', 'fog_density')}}
            self.front_camera = FrontCamera(self, world, self.vehicle, self.output, config, weather_record)
            self.capture_started = world.get_snapshot().timestamp.elapsed_seconds
        ready = {'carla_version': server_version, 'map': map_name,
                 'profile': self.get_parameter('profile').value,
                 'target_speed_kmh': 60.0 if (self.speed_trial or self.town_trial) else 7.2,
                 'corner_speed_kmh': self.get_parameter('corner_speed_kmh').value,
                 'corner_speed_semantics': ('fixed_corner_steering_experiment' if self.get_parameter('fixed_corner_speed').value
                                            else 'additional_cap_with_curvature_limit'),
                 'steering_limit_deg': self.get_parameter('steering_limit_deg').value,
                 'route_length_m': sum(a.transform.location.distance(b.transform.location)
                                      for a, b in zip(self.route, self.route[1:])),
                 'vehicle_id': self.vehicle.id, 'spawn_index': spawn_index,
                 'initial_frame': initial_frame,
                 'start_location_carla_m': {axis: getattr(self.start_location, axis) for axis in ('x', 'y', 'z')},
                 'wheelbase_m': wheelbase, 'max_steer_angle_rad': max_steer,
                 'steering_curve_kmh': steering_curve,
                 'traffic_light_recognition': 'not part of this commissioning test',
                 'position_source': 'simulator_ground_truth',
                 'path_source': 'MOCK commissioning route from map'}
        if self.capture:
            ready.update(camera_dataset=True, capture_weather=weather_record,
                         purpose='S1 perception input acquisition, not sensor-based autonomous driving')
        ready_file = self.output/'ready.json.tmp'
        ready_file.write_text(json.dumps(ready, indent=2))
        ready_file.replace(self.output/'ready.json')
        self.get_logger().info(f'READY: {map_name}; truth odometry, MOCK path; brake held until valid commands')
        self.timer = self.create_timer(0.05, self.step,
            clock=Clock(clock_type=ClockType.STEADY_TIME))

    def cross_track(self, location):
        if self.route_geometry is not None:
            self.route_position = self.route_geometry.locate(location.x, -location.y)
            return self.route_position.cross_track
        start, end = self.route[0].transform.location, self.route[-1].transform.location
        dx, dy = end.x-start.x, end.y-start.y
        return abs(dx*(location.y-start.y)-dy*(location.x-start.x))/max(.01, math.hypot(dx, dy))

    def receive_control(self, command):
        # Ignore an out-of-order older command rather than refreshing its age.
        if self.command is not None and seconds(command.header.stamp) < seconds(self.command.header.stamp):
            return
        self.command, self.command_received = command, time.monotonic()

    def receive_phase(self, message):
        self.phase = message.data

    def receive_target(self, message):
        if math.isfinite(message.data):
            self.target_kmh = message.data

    def record_plan(self, plan):
        self.plan_log.write(json.dumps({'stamp': seconds(plan.header.stamp),
            'plan_id': plan.plan_id, 'source_perception_id': plan.source_perception_id,
            'mode': plan.mode, 'valid': plan.valid, 'valid_for_s': seconds(plan.valid_for),
            'target_speed_mps': plan.target_speed_mps, 'emergency_stop': plan.emergency_stop,
            'frame_id': plan.header.frame_id, 'path_points': len(plan.target_path.poses),
            'reason': plan.reason}) + '\n')

    def step(self):
        snapshot, actor_state = vehicle_sample(self.world, self.vehicle.id)
        sim_time = snapshot.timestamp.elapsed_seconds
        velocity = actor_state.get_velocity()
        speed = ground_speed(velocity)
        distance = self.travelled if self.town_trial else ground_distance(actor_state.get_transform().location, self.start_location)
        reason = validate_command(self.command, sim_time, self.command_received,
                                  time.monotonic(), speed)
        if self.collisions:
            reason = 'collision_latched'
        elif speed > (LIMIT_MPS if (self.speed_trial or self.town_trial) else 3.5):
            reason = 'demo_speed_limit'
        elif distance > (self.route_geometry.length+25 if self.town_trial else (800.0 if self.speed_trial else 28.0)):
            reason = 'demo_distance_limit'
        elif (self.speed_trial or self.town_trial) and self.cross_track(actor_state.get_transform().location) > (1.25 if self.town_trial else 1.4):
            reason = 'demo_lane_departure'
        if self.front_camera is not None:
            status = self.front_camera.recorder.status()
            if status['error']:
                reason = 'demo_camera_write_error'
            elif status['last_timestamp'] is None and sim_time-self.capture_started > 5:
                reason = 'demo_camera_missing'
            elif status['last_timestamp'] is not None and sim_time-status['last_timestamp'] > 1.:
                reason = 'demo_camera_stale'
        if self.town_trial:
            if reason.startswith(('demo_', 'collision_')):
                self.guard_latched = reason
            if self.guard_latched:
                reason = self.guard_latched
        emergency = self.command is not None and self.command.emergency_stop
        forced_stop = bool(reason or emergency)
        if forced_stop:
            throttle, brake, steer = 0.0, 1.0, 0.0
            if not reason:
                reason = self.command.reason or 'emergency_stop'
            hand_brake = False
        else:
            throttle, brake, steer = self.command.throttle, self.command.brake, self.command.steer
            hand_brake = self.command.hand_brake
            reason = self.command.reason
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=throttle, brake=brake, steer=steer, hand_brake=hand_brake))
        lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
        if brake > 0:
            lights |= carla.VehicleLightState.Brake
        hazards = forced_stop or (self.command is not None and self.command.hazard_lights)
        if hazards:
            lights |= carla.VehicleLightState.LeftBlinker | carla.VehicleLightState.RightBlinker
        self.vehicle.set_light_state(carla.VehicleLightState(lights))
        frame = self.world.tick(5.0)
        snapshot, actor_state = vehicle_sample(self.world, self.vehicle.id, expected_frame=frame)
        if self.front_camera is not None:
            self.front_camera.observe(snapshot, actor_state)
        transform = actor_state.get_transform()
        self.travelled += ground_distance(transform.location, self.last_location)
        self.last_location = transform.location
        cross_track = self.cross_track(transform.location)
        velocity = actor_state.get_velocity()
        sim_time = snapshot.timestamp.elapsed_seconds
        timestamp = stamp(sim_time)
        self.clock_pub.publish(ClockMessage(clock=timestamp))
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = timestamp, 'map'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = transform.location.x
        odom.pose.pose.position.y = -transform.location.y
        odom.pose.pose.position.z = transform.location.z
        yaw = -math.radians(transform.rotation.yaw)
        odom.pose.pose.orientation.z = math.sin(yaw/2)
        odom.pose.pose.orientation.w = math.cos(yaw/2)
        # Odometry twist is expressed in child_frame_id, not the world frame.
        vx, vy = velocity.x, -velocity.y
        odom.twist.twist.linear.x = math.cos(yaw)*vx+math.sin(yaw)*vy
        odom.twist.twist.linear.y = -math.sin(yaw)*vx+math.cos(yaw)*vy
        odom.twist.twist.linear.z = velocity.z
        odom.twist.twist.angular.z = -math.radians(actor_state.get_angular_velocity().z)
        self.odom_pub.publish(odom)
        if self.ticks == 0:
            path = Path()
            path.header = odom.header
            for waypoint in self.route:
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x = waypoint.transform.location.x
                pose.pose.position.y = -waypoint.transform.location.y
                pose.pose.position.z = waypoint.transform.location.z
                angle = -math.radians(waypoint.transform.rotation.yaw)
                pose.pose.orientation.z, pose.pose.orientation.w = math.sin(angle/2), math.cos(angle/2)
                path.poses.append(pose)
            self.route_pub.publish(path)
        if self.get_parameter('follow_camera').value:
            forward = transform.get_forward_vector()
            location = transform.location
            camera_location = carla.Location(x=location.x-forward.x*8,
                y=location.y-forward.y*8, z=location.z+5)
            self.world.get_spectator().set_transform(carla.Transform(
                camera_location, carla.Rotation(pitch=-20, yaw=transform.rotation.yaw)))
        if (self.speed_trial or self.town_trial) and self.ticks % 2 == 0:
            label_location = carla.Location(x=transform.location.x,
                y=transform.location.y, z=transform.location.z+2.0)
            self.world.debug.draw_string(label_location,
                f'{ground_speed(velocity)*3.6:.1f} km/h | target {self.target_kmh:.0f}',
                draw_shadow=True, color=carla.Color(255, 255, 255),
                life_time=.11, persistent_lines=False)
        self.writer.writerow({'sim_time': sim_time, 'wall_time': time.monotonic(),
            'phase': self.phase, 'speed_mps': ground_speed(velocity),
            'distance_m': self.travelled if self.town_trial else ground_distance(transform.location, self.start_location),
            'throttle': throttle, 'brake': brake, 'steer': steer, 'reason': reason,
            'collisions': len(self.collisions),
            'carla_x_m': transform.location.x, 'carla_y_m': transform.location.y,
            'carla_z_m': transform.location.z, 'speed_kmh': ground_speed(velocity)*3.6,
            'target_kmh': self.target_kmh,
            'cross_track_m': cross_track,
            'route_progress_m': self.route_position.progress if self.town_trial else '',
            'route_remaining_m': self.route_position.remaining if self.town_trial else '',
            'route_curvature_1pm': self.route_position.curvature if self.town_trial else '',
            'source_plan_id': self.command.source_plan_id if self.command is not None else 0,
            'hazard_lights': int(hazards)})
        self.ticks += 1
        if self.ticks % 10 == 0:
            self.log_file.flush()
            if self.plan_log is not None:
                self.plan_log.flush()
        if reason != self.last_reason:
            self.get_logger().info(f'{reason}: speed={ground_speed(velocity):.2f} m/s')
            self.last_reason = reason

    def close(self):
        if self.vehicle is not None:
            try:
                self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            except RuntimeError:
                pass
        if self.front_camera is not None:
            self.front_camera.close()
            self.front_camera = None
        if self.collision_sensor is not None:
            try:
                self.collision_sensor.stop()
                self.collision_sensor.destroy()
            except RuntimeError:
                pass
        if self.vehicle is not None:
            try:
                self.vehicle.destroy()
            except RuntimeError:
                pass
        if self.world is not None and self.original_settings is not None:
            try:
                self.world.apply_settings(self.original_settings)
                self.world.set_weather(self.original_weather)
            except RuntimeError:
                pass
        if self.log_file is not None:
            self.log_file.close()
        if self.plan_log is not None:
            self.plan_log.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CarlaBridge()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
