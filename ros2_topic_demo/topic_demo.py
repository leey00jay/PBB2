#!/usr/bin/env python3
"""ROS 2 topic exercise only: mock signals -> target speed -> logging.

No CARLA connection, camera inference, or vehicle actuation is performed.
String/Float32 are deliberately used for a first messaging exercise;
production messages must include timestamps, frames, validity and source.
"""

import argparse
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, String


SIGNAL_TOPIC = '/pp/demo/traffic_light'
SPEED_TOPIC = '/pp/demo/target_speed'
TIMEOUT_SECONDS = 0.5


class PerceptionDemo(Node):
    """Publish mock states; replace this input with camera results later."""

    def __init__(self):
        super().__init__('pp_demo_perception')
        self.publisher = self.create_publisher(String, SIGNAL_TOPIC, 1)
        self.started_at = time.monotonic()
        self.last_state = None
        self.timer = self.create_timer(0.1, self.publish_signal)
        self.get_logger().info('DEMO ONLY: publishing mock signals; no camera input')

    def publish_signal(self):
        states = ('RED', 'GREEN', 'YELLOW', 'UNKNOWN')
        index = int((time.monotonic() - self.started_at) / 2.0) % len(states)
        state = states[index]
        self.publisher.publish(String(data=state))
        if state != self.last_state:
            self.get_logger().info(f'MOCK signal={state}')
            self.last_state = state


class PlanningDemo(Node):
    """Convert fresh demo GREEN to 5 m/s; all other inputs to zero.

    This is an educational rule, not a traffic-light stopping planner.
    A real planner also needs stop-line distance and intersection context.
    """

    def __init__(self):
        super().__init__('pp_demo_planning')
        self.state = 'UNKNOWN'
        self.received_at = None
        self.last_report = None
        self.subscription = self.create_subscription(
            String, SIGNAL_TOPIC, self.receive_signal, 1)
        self.publisher = self.create_publisher(Float32, SPEED_TOPIC, 1)
        self.timer = self.create_timer(0.1, self.publish_speed)

    def receive_signal(self, message):
        self.state = message.data.strip().upper()
        self.received_at = time.monotonic()

    def publish_speed(self):
        fresh = (self.received_at is not None
                 and time.monotonic() - self.received_at < TIMEOUT_SECONDS)
        state = self.state if fresh else 'STALE'
        target_speed = 5.0 if state == 'GREEN' else 0.0
        self.publisher.publish(Float32(data=target_speed))
        report = (state, target_speed)
        if report != self.last_report:
            self.get_logger().info(
                f'signal={state} -> target_speed={target_speed:.1f} m/s')
            self.last_report = report


class ControlDemo(Node):
    """Print the received target; never sends commands to a vehicle."""

    def __init__(self):
        super().__init__('pp_demo_control')
        self.received_at = None
        self.last_speed = None
        self.stale_reported = False
        self.subscription = self.create_subscription(
            Float32, SPEED_TOPIC, self.receive_speed, 1)
        self.timer = self.create_timer(0.1, self.check_timeout)

    def receive_speed(self, message):
        self.received_at = time.monotonic()
        if message.data != self.last_speed or self.stale_reported:
            self.get_logger().info(
                f'RECEIVED target_speed={message.data:.1f} m/s (log only)')
        self.last_speed = message.data
        self.stale_reported = False

    def check_timeout(self):
        stale = (self.received_at is None
                 or time.monotonic() - self.received_at >= TIMEOUT_SECONDS)
        if stale and not self.stale_reported:
            self.get_logger().warning(
                'STALE target: a real controller must apply its stop policy')
            self.stale_reported = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('perception', 'planning', 'control'))
    arguments, ros_arguments = parser.parse_known_args()
    rclpy.init(args=ros_arguments)
    nodes = {
        'perception': PerceptionDemo,
        'planning': PlanningDemo,
        'control': ControlDemo,
    }
    node = None
    try:
        node = nodes[arguments.role]()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
