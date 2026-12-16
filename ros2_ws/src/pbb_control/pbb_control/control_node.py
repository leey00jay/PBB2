"""시뮬레이션 시각 기준 20 Hz 제어."""
import json
import math
import os
from pathlib import Path
import time

import rclpy
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Control, Planning
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from .core import HazardHold, command_flags, command_turn_signal, compute_control, seconds
from .longitudinal import SpeedPI
from .slip import SlipControl


def make_command(result, command_id, plan, stamp):
    command = Control()
    command.header.stamp = stamp
    command.header.frame_id = 'base_link'
    command.command_id = command_id
    command.source_plan_id = plan.plan_id if plan else 0
    command.valid = True
    command.valid_for = Duration(nanosec=200_000_000)
    command.throttle, command.brake, command.steer, command.reason = result
    command.emergency_stop, command.hazard_lights, command.horn = command_flags(
        plan, command.reason)
    command.turn_signal = command_turn_signal(plan, command.reason)
    return command


def log_record(command, odom, details):
    speed = None
    if odom:
        v = odom.twist.twist.linear
        speed = math.hypot(v.x, v.y)
    row = dict(stamp=seconds(command.header.stamp), command_id=command.command_id,
               source_plan_id=command.source_plan_id, speed_mps=speed,
               throttle=command.throttle, brake=command.brake, steer=command.steer,
               emergency_stop=command.emergency_stop, hazard_lights=command.hazard_lights,
               turn_signal=command.turn_signal, horn=command.horn, reason=command.reason, **details)
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in row.items()}


class Controller(Node):
    def __init__(self):
        super().__init__('control_node', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        root = self.declare_parameter('project_dir', str(Path.cwd())).value
        config = json.loads((Path(root) / 'config/control.json').read_text())
        def param(name):
            return self.declare_parameter(name, config[name]).value

        curve = self.declare_parameter(
            'steering_curve_json', json.dumps(config['steering_curve_kmh'])).value
        self.speed_controller = SpeedPI(max_throttle=param('max_throttle'))
        self.settings = dict(wheelbase=param('wheelbase_m'),
                             max_steer_angle=param('max_steer_angle_rad'),
                             max_speed=param('max_speed_mps'),
                             steering_curve=json.loads(curve),
                             stop_line_margin=param('stop_line_margin_m'),
                             stop_point_margin=param('stop_point_margin_m'))
        self.slip = SlipControl(param('slip_compensation'), **config['slip'])
        self.hazard_hold = HazardHold()
        self.plan = self.odom = self.imu = None
        self.plan_received = self.odom_received = self.imu_received = None
        self.command_id = 0
        self.last_step = time.monotonic()
        self.log_file = None
        if os.getenv('PBB_RUN_DIR'):
            folder = Path(os.environ['PBB_RUN_DIR'])
            folder.mkdir(parents=True, exist_ok=True)
            self.log_file = (folder / 'control.jsonl').open('a', buffering=1)
        self.publisher = self.create_publisher(Control, '/control', 1)
        self.plan_sub = self.create_subscription(Planning, '/planning', self.on_plan, 1)
        self.odom_sub = self.create_subscription(
            Odometry, '/localization/odometry', self.on_odom, qos_profile_sensor_data)
        self.imu_sub = self.create_subscription(
            Imu, '/sensors/imu', self.on_imu, qos_profile_sensor_data)
        self.timer = self.create_timer(.05, self.step)
        self.watchdog = self.create_timer(.05, self.check_clock,
            clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_plan(self, message):
        was_emergency = self.plan and (self.plan.emergency_stop or
                                      self.plan.mode == Planning.EMERGENCY_BRAKE)
        self.plan, self.plan_received = message, time.monotonic()
        if not was_emergency and (message.emergency_stop or message.mode == Planning.EMERGENCY_BRAKE):
            self.step()

    def on_odom(self, message):
        self.odom, self.odom_received = message, time.monotonic()

    def on_imu(self, message):
        self.imu, self.imu_received = message, time.monotonic()

    def check_clock(self):
        if time.monotonic() - self.last_step >= .5:
            self.step(clock_stalled=True)

    def step(self, clock_stalled=False):
        now = self.get_clock().now()
        wall = time.monotonic()
        details = {}
        if clock_stalled or self.count_publishers('/planning') > 1:
            self.speed_controller.reset()
            self.slip.reset()
            result = (0., 1., 0., 'clock_stalled' if clock_stalled else 'planning_multiple_publishers')
            details.update(target_speed_mps=0., slip_state='NORMAL',
                           slip_compensation=self.slip.enabled)
        else:
            self.last_step = wall
            result = compute_control(
                self.plan, self.odom, now.nanoseconds*1e-9,
                self.plan_received, self.odom_received, wall,
                speed_controller=self.speed_controller, details=details, slip=self.slip,
                imu=self.imu, imu_received=self.imu_received, **self.settings)
        self.command_id += 1
        command = make_command(result, self.command_id, self.plan, now.to_msg())
        self.hazard_hold.apply(command, now.nanoseconds)
        self.publisher.publish(command)
        if self.log_file:
            record = log_record(command, self.odom, details)
            self.log_file.write(json.dumps(record, allow_nan=False) + '\n')


def main(args=None):
    rclpy.init(args=args)
    node = Controller()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.log_file:
            node.log_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
