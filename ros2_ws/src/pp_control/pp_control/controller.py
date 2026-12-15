import time
import json

import rclpy
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Control, Planning
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter

from .core import compute_control
from .longitudinal import SpeedPI
from .lateral import validate_steering_curve, validate_steering_limit


class Controller(Node):
    def __init__(self):
        super().__init__('pp_controller', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.declare_parameter('wheelbase_m', 2.8)
        self.declare_parameter('max_steer_angle_rad', 0.7)
        self.declare_parameter('max_speed_mps', 3.0)
        self.declare_parameter('max_throttle', 0.35)
        self.declare_parameter('use_pi', False)
        self.declare_parameter('town_tracking', False)
        self.declare_parameter('steering_limit_deg', 0.0)
        validate_steering_limit(self.get_parameter('steering_limit_deg').value)
        self.declare_parameter('steering_curve_json', '[]')
        self.steering_curve = json.loads(self.get_parameter('steering_curve_json').value)
        if self.get_parameter('town_tracking').value:
            validate_steering_curve(self.steering_curve)
        self.speed_controller = SpeedPI(max_throttle=self.get_parameter('max_throttle').value) if self.get_parameter('use_pi').value else None
        self.plan = self.odom = None
        self.plan_received = self.odom_received = None
        self.last_reason = None
        self.command_id = 0
        self.publisher = self.create_publisher(Control, '/control', 1)
        self.plan_sub = self.create_subscription(Planning, '/planning', self.on_plan, 1)
        self.odom_sub = self.create_subscription(
            Odometry, '/localization/odometry', self.on_odom, 1)
        self.timer = self.create_timer(0.05, self.step,
            clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_plan(self, message):
        self.plan, self.plan_received = message, time.monotonic()

    def on_odom(self, message):
        self.odom, self.odom_received = message, time.monotonic()

    def step(self):
        now = self.get_clock().now()
        result = compute_control(
            self.plan, self.odom, now.nanoseconds*1e-9,
            self.plan_received, self.odom_received, time.monotonic(),
            self.get_parameter('wheelbase_m').value,
            self.get_parameter('max_steer_angle_rad').value,
            max_speed=self.get_parameter('max_speed_mps').value,
            speed_controller=self.speed_controller,
            town_tracking=self.get_parameter('town_tracking').value,
            steering_curve=self.steering_curve,
            steering_limit_deg=self.get_parameter('steering_limit_deg').value)
        if self.count_publishers('/planning') > 1:
            if self.speed_controller is not None:
                self.speed_controller.reset()
            result = (0., 1., 0., 'planning_multiple_publishers')
        throttle, brake, steer, reason = result
        command = Control()
        command.header.stamp = now.to_msg()
        command.header.frame_id = 'base_link'
        self.command_id += 1
        command.command_id = self.command_id
        command.source_plan_id = self.plan.plan_id if self.plan is not None else 0
        command.valid = True
        command.valid_for = Duration(nanosec=200_000_000)
        command.throttle, command.brake, command.steer = throttle, brake, steer
        command.emergency_stop = reason not in (
            'tracking', 'tracking_slowdown', 'planning_stop',
            'zero_target_speed', 'at_stop_target')
        command.hazard_lights = command.emergency_stop
        command.reason = reason
        self.publisher.publish(command)
        if reason != self.last_reason:
            self.get_logger().info(f'{reason}: throttle={throttle:.2f}, brake={brake:.2f}')
            self.last_reason = reason


def main(args=None):
    rclpy.init(args=args)
    node = Controller()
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
