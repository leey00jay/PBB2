"""Real local ROS pub/sub with synthetic sensors; no CARLA physics claim."""
import time
import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from pp_interfaces.msg import Control, Planning
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

from pp_control.controller import Controller
from pp_control.demo_planner import DemoPlanner
from pp_control.team_planner import TeamPlanner


def test_mock_planning_to_control_and_dropout():
    rclpy.init()
    source, planner, controller = Node('synthetic_commissioning_input'), DemoPlanner(), Controller()
    executor = SingleThreadedExecutor()
    nodes = [source, planner, controller]
    for node in nodes:
        executor.add_node(node)
    clock_pub = source.create_publisher(Clock, '/clock', 10)
    odom_pub = source.create_publisher(Odometry, '/localization/odometry', 1)
    route_pub = source.create_publisher(Path, '/demo/reference_path',
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    seen, phases = [], []
    subscriptions = [source.create_subscription(Control, '/control', seen.append, 100),
                     source.create_subscription(String, '/demo/phase', lambda m: phases.append(m.data), 100)]
    route = Path()
    route.header.frame_id = 'map'
    for x in range(0, 30, 2):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = float(x)
        pose.pose.orientation.w = 1.0
        route.poses.append(pose)
    odom = Odometry()
    odom.header.frame_id = 'map'
    odom.child_frame_id = 'base_link'
    odom.pose.pose.orientation.w = 1.0
    wall_start = time.monotonic()
    step = 0
    try:
        while time.monotonic()-wall_start < 21:
            tick_start = time.monotonic()
            step += 1
            sec, nsec = divmod(1_000_000_000+step*50_000_000, 1_000_000_000)
            timestamp = Time(sec=sec, nanosec=nsec)
            clock_pub.publish(Clock(clock=timestamp))
            odom.header.stamp = timestamp
            odom_pub.publish(odom)
            if step % 10 == 1:
                route_pub.publish(route)
            while time.monotonic()-tick_start < .05:
                executor.spin_once(timeout_sec=.002)
            if (phases and phases[-1] == 'PLANNING_DROPOUT'
                    and any(m.reason == 'planning_expired' for m in seen)
                    and any(m.reason == 'planning_wall_timeout' for m in seen)):
                break
        assert {'WARMUP_STOP', 'DRIVE', 'BRAKE', 'DRIVE_AGAIN', 'PLANNING_DROPOUT'} <= set(phases)
        assert any(m.throttle > 0 and m.brake == 0 and m.reason == 'tracking' for m in seen)
        assert any(m.brake == 1 and m.reason == 'planning_stop' for m in seen)
        assert any(m.brake == 1 and m.emergency_stop and m.reason == 'planning_expired' for m in seen)
        assert seen[-1].reason == 'planning_wall_timeout'
        assert seen[-1].throttle == 0 and seen[-1].brake == 1
        assert all(not (m.throttle > 0 and m.brake > 0) for m in seen)
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


def test_60kmh_ros_pipeline_with_synthetic_vehicle_dynamics():
    """Check the real node parameters and topics; this is not CARLA physics."""
    rclpy.init(args=['--ros-args', '-p', 'profile:=speed60', '-p', 'use_pi:=true',
                     '-p', 'max_speed_mps:=18.055555555555557', '-p', 'max_throttle:=0.8'])
    source, planner, controller = Node('synthetic_speed60_vehicle'), DemoPlanner(), Controller()
    executor = SingleThreadedExecutor()
    nodes = [source, planner, controller]
    for node in nodes:
        executor.add_node(node)
    clock_pub = source.create_publisher(Clock, '/clock', 10)
    odom_pub = source.create_publisher(Odometry, '/localization/odometry', 1)
    route_pub = source.create_publisher(Path, '/demo/reference_path',
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    seen, phases = [], []
    subscriptions = [source.create_subscription(Control, '/control', seen.append, 100),
        source.create_subscription(String, '/demo/phase', lambda m: phases.append(m.data), 100)]
    route = Path()
    route.header.frame_id = 'map'
    for x in range(0, 902, 2):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = float(x)
        pose.pose.orientation.w = 1.0
        route.poses.append(pose)
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = 'map', 'base_link'
    odom.pose.pose.orientation.w = 1.0
    speed, distance, peak, step = 0.0, 0.0, 0.0, 0
    started = time.monotonic()
    try:
        assert controller.speed_controller is not None
        assert controller.get_parameter('max_speed_mps').value > 60/3.6
        while time.monotonic()-started < 50:
            tick_start = time.monotonic()
            if seen:
                throttle, brake = seen[-1].throttle, seen[-1].brake
                speed = max(0.0, speed+(4*throttle-.07*speed-8*brake)*.05)
            distance += speed*.05
            peak = max(peak, speed)
            step += 1
            sec, nsec = divmod(1_000_000_000+step*50_000_000, 1_000_000_000)
            timestamp = Time(sec=sec, nanosec=nsec)
            clock_pub.publish(Clock(clock=timestamp))
            odom.header.stamp = timestamp
            odom.pose.pose.position.x = distance
            odom.twist.twist.linear.x = speed
            odom_pub.publish(odom)
            if step % 10 == 1:
                route_pub.publish(route)
            while time.monotonic()-tick_start < .05:
                executor.spin_once(timeout_sec=.002)
            if (phases and phases[-1] == 'PLANNING_DROPOUT' and speed < .2
                    and seen[-1].reason == 'planning_wall_timeout'):
                break
        assert {'ACCELERATE_60', 'CRUISE_60', 'PLANNING_DROPOUT'} <= set(phases)
        assert 58 <= peak*3.6 <= 65
        assert speed < .2 and seen[-1].brake == 1 and seen[-1].throttle == 0
        assert all(m.reason != 'target_speed_out_of_range' for m in seen)
        assert any(m.reason == 'planning_expired' and m.brake == 1 for m in seen)
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('profile,corner_speed,steering_limit', [('town_route', 0., 0.), ('camera_capture', 50., 0.), ('camera_capture', 50., 12.)])
def test_town_profile_parameters_local_path_and_abort_over_ros(profile, corner_speed, steering_limit):
    """Fast integration check with explicit synthetic pose inputs, not physics."""
    rclpy.init(args=['--ros-args', '-p', 'profile:=' + profile, '-p', 'use_pi:=true',
        '-p', 'corner_speed_kmh:=' + str(corner_speed),
        '-p', 'fixed_corner_speed:=' + str(bool(steering_limit)).lower(),
        '-p', 'steering_limit_deg:=' + str(steering_limit),
        '-p', 'max_speed_mps:=18.055555555555557', '-p', 'max_throttle:=0.8',
        '-p', 'town_tracking:=true', '-p', "steering_curve_json:='[[0.0, 1.0], [60.0, 0.8]]'"])
    source, planner, controller = Node('synthetic_town_input'), DemoPlanner(), Controller()
    executor = SingleThreadedExecutor()
    nodes = [source, planner, controller]
    for node in nodes:
        executor.add_node(node)
    clock_pub = source.create_publisher(Clock, '/clock', 10)
    odom_pub = source.create_publisher(Odometry, '/localization/odometry', 1)
    route_pub = source.create_publisher(Path, '/demo/reference_path',
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    plans, commands = [], []
    subscriptions = [source.create_subscription(Planning, '/planning', plans.append, 100),
                     source.create_subscription(Control, '/control', commands.append, 100)]
    route = Path()
    route.header.frame_id = 'map'
    for x in range(200):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = float(x)
        pose.pose.orientation.w = 1.
        route.poses.append(pose)
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = 'map', 'base_link'
    odom.pose.pose.orientation.w = 1.
    try:
        assert controller.steering_curve == [[0., 1.], [60., .8]]
        for step in range(100):
            tick_start = time.monotonic()
            timestamp = Time(sec=1+step//20, nanosec=(step % 20)*50_000_000)
            clock_pub.publish(Clock(clock=timestamp))
            odom.header.stamp = timestamp
            odom.pose.pose.position.y = 2. if step >= 70 else 0.
            odom_pub.publish(odom)
            if step % 10 == 1:
                route_pub.publish(route)
            while time.monotonic()-tick_start < .05:
                executor.spin_once(timeout_sec=.002)
        assert any(p.mode == Planning.FOLLOW and abs(p.target_speed_mps-60/3.6) < .001 for p in plans)
        assert planner.town_trial.geometry.corner_speed_kmh == corner_speed
        assert planner.town_trial.geometry.fixed_corner_speed == bool(steering_limit)
        assert controller.get_parameter('steering_limit_deg').value == steering_limit
        assert all(2 <= len(p.target_path.poses) <= 84 for p in plans)
        assert any(c.throttle > 0 for c in commands)
        assert plans[-1].reason.endswith('ROUTE_ABORT')
        assert commands[-1].brake == 1 and commands[-1].throttle == 0
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


def test_team_planner_publishes_decisions_and_duplicate_publisher_stops_control():
    rclpy.init(args=['--ros-args', '-p', 'use_pi:=true', '-p',
                     'max_speed_mps:=18.055555555555557', '-p', 'max_throttle:=0.8'])
    source, planner, controller = Node('team_planning_test_input'), TeamPlanner(), Controller()
    executor = SingleThreadedExecutor()
    nodes = [source, planner, controller]
    for node in nodes:
        executor.add_node(node)
    clock_pub = source.create_publisher(Clock, '/clock', 10)
    odom_pub = source.create_publisher(Odometry, '/localization/odometry', 1)
    route_pub = source.create_publisher(Path, '/demo/reference_path',
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    plans, commands = [], []
    subscriptions = [source.create_subscription(Planning, '/planning', plans.append, 100),
                     source.create_subscription(Control, '/control', commands.append, 100)]
    path = Path()
    path.header.frame_id = 'map'
    for i in range(300):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x, pose.pose.orientation.w = float(i), 1.
        path.poses.append(pose)
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = 'map', 'base_link'
    odom.pose.pose.orientation.w = 1.
    intruder = None
    try:
        for step in range(90):
            tick_start = time.monotonic()
            timestamp = Time(sec=1+step//20, nanosec=(step % 20)*50_000_000)
            clock_pub.publish(Clock(clock=timestamp))
            odom.header.stamp = timestamp
            # Synthetic input for mode transitions, not a physical drive.
            odom.twist.twist.linear.x = 60/3.6 if step >= 40 else 0.
            odom_pub.publish(odom)
            if step % 10 == 1:
                route_pub.publish(path)
            if step == 70:
                intruder = source.create_publisher(Planning, '/planning', 1)
            while time.monotonic()-tick_start < .05:
                executor.spin_once(timeout_sec=.002)
        assert any(p.mode == Planning.FOLLOW and abs(p.target_speed_mps-60/3.6) < .001 for p in plans)
        assert any(p.mode == Planning.CAUTIOUS and abs(p.target_speed_mps-30/3.6) < .001 for p in plans)
        assert all(p.source_perception_id == 0 for p in plans)
        assert all(p.valid_for.nanosec == 250_000_000 for p in plans)
        assert any(c.source_plan_id in {p.plan_id for p in plans} and c.reason.startswith('tracking') for c in commands)
        assert commands[-1].reason == 'planning_multiple_publishers'
        assert commands[-1].brake == 1 and commands[-1].throttle == 0
        assert commands[-1].emergency_stop and commands[-1].hazard_lights
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()
