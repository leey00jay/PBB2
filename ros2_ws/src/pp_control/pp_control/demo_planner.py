"""Explicit MOCK planner for control commissioning, not autonomous perception."""
import time
import math

import rclpy
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry, Path
from pp_interfaces.msg import Planning
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String, Float32
from .speed_trial import SpeedTrial
from .town_route import TownTrial


class DemoPlanner(Node):
    def __init__(self):
        super().__init__('pp_mock_planner', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.declare_parameter('quiet', False)
        self.declare_parameter('profile', 'low_speed')
        self.declare_parameter('corner_speed_kmh', 0.0)
        self.declare_parameter('fixed_corner_speed', False)
        self.speed_trial = SpeedTrial()
        self.town_trial = None
        self.route = self.odom = None
        self.started = None
        self.sequence = 0
        self.phase = None
        self.pub = self.create_publisher(Planning, '/planning', 1)
        self.phase_pub = self.create_publisher(String, '/demo/phase', 1)
        self.target_pub = self.create_publisher(Float32, '/demo/target_speed_kmh', 1)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.route_sub = self.create_subscription(Path, '/demo/reference_path', self.on_route, qos)
        self.odom_sub = self.create_subscription(Odometry, '/localization/odometry', self.on_odom, 1)
        self.timer = self.create_timer(0.05, self.step,
            clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_route(self, message):
        self.route = message
        if self.get_parameter('profile').value in ('town_route', 'camera_capture') and self.town_trial is None:
            self.town_trial = TownTrial([(p.pose.position.x, p.pose.position.y) for p in message.poses],
                corner_speed_kmh=self.get_parameter('corner_speed_kmh').value,
                fixed_corner_speed=self.get_parameter('fixed_corner_speed').value)

    def on_odom(self, message):
        self.odom = message

    def step(self):
        now = self.get_clock().now()
        if self.route is None or self.odom is None or now.nanoseconds == 0:
            return
        if self.started is None:
            self.started = now.nanoseconds*1e-9
        elapsed = now.nanoseconds*1e-9-self.started
        if self.get_parameter('profile').value in ('town_route', 'camera_capture'):
            position = self.odom.pose.pose.position
            velocity = self.odom.twist.twist.linear
            phase, speed = self.town_trial.update(now.nanoseconds*1e-9,
                math.hypot(velocity.x, velocity.y), position.x, position.y)
        elif self.get_parameter('profile').value == 'speed60':
            position = self.odom.pose.pose.position
            end = self.route.poses[-1].pose.position
            velocity = self.odom.twist.twist.linear
            phase, speed = self.speed_trial.update(now.nanoseconds*1e-9,
                math.hypot(velocity.x, velocity.y), math.hypot(end.x-position.x, end.y-position.y))
        elif elapsed < 2:
            phase, speed = 'WARMUP_STOP', 0.0
        elif elapsed < 7:
            phase, speed = 'DRIVE', 2.0
        elif elapsed < 10:
            phase, speed = 'BRAKE', 0.0
        elif elapsed < 14:
            phase, speed = 'DRIVE_AGAIN', 2.0
        else:
            # Do not publish stop here: let the controller detect missing plans.
            phase, speed = 'PLANNING_DROPOUT', 0.0
        self.phase_pub.publish(String(data=phase))
        self.target_pub.publish(Float32(data=speed*3.6))
        if phase != self.phase:
            self.get_logger().info(f'MOCK phase={phase}, target={speed} m/s')
            self.phase = phase
        if phase == 'PLANNING_DROPOUT' or self.get_parameter('quiet').value:
            return
        plan = Planning()
        plan.header.stamp = now.to_msg()
        plan.header.frame_id = 'map'
        self.sequence += 1
        plan.plan_id = self.sequence
        plan.valid = True
        plan.valid_for = Duration(nanosec=250_000_000)
        plan.mode = Planning.FOLLOW if speed > 0 else Planning.STOP
        plan.target_path = self.route
        if self.town_trial is not None:
            index = self.town_trial.position.index
            local_path = Path()
            local_path.header = plan.header
            local_path.poses = self.route.poses[max(0, index-3):index+81]
            plan.target_path = local_path
        plan.target_speed_mps = speed
        plan.reason = 'MOCK commissioning plan: ' + phase
        self.pub.publish(plan)


def main(args=None):
    rclpy.init(args=args)
    node = DemoPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
