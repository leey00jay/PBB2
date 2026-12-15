"""Runnable handoff example: no CARLA import, only ROS messages and geometry.

Replace decide() with the planning teammate's decision logic. This example
uses scripted requests and simulator-derived paths, not camera perception.
"""
import math
import time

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

from .core import seconds
from .planning_trial import Decision, PlanningTrial
from .town_route import TownTrial


class TeamPlanner(Node):
    def __init__(self):
        super().__init__('pp_team_planner_example', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.route = self.odom = self.trial = None
        self.odom_received = None
        self.sequence = 0
        self.last_phase = None
        self.requests = PlanningTrial()
        self.pub = self.create_publisher(Planning, '/planning', 1)
        self.phase_pub = self.create_publisher(String, '/demo/phase', 1)
        self.target_pub = self.create_publisher(Float32, '/demo/target_speed_kmh', 1)
        self.route_sub = self.create_subscription(Path, '/demo/reference_path', self.on_route,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.odom_sub = self.create_subscription(Odometry, '/localization/odometry', self.on_odom, 1)
        self.timer = self.create_timer(.05, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_route(self, message):
        # This commissioning session has one fixed route.
        if self.route is None:
            self.trial = TownTrial([(p.pose.position.x, p.pose.position.y) for p in message.poses])
            self.route = message

    def on_odom(self, message):
        self.odom, self.odom_received = message, time.monotonic()

    def decide(self, now):
        """Team integration point: return a Decision from actual planning inputs."""
        p, v = self.odom.pose.pose.position, self.odom.twist.twist.linear
        speed = math.hypot(v.x, v.y)
        phase, cap = self.trial.update(now, speed, p.x, p.y)
        return self.requests.update(now, speed, phase, cap, self.trial.position.curvature)

    def step(self):
        now = self.get_clock().now()
        sim = now.nanoseconds*1e-9
        if self.route is None or self.odom is None or sim == 0:
            return  # Controller holds brake until valid input exists.
        if (time.monotonic()-self.odom_received >= .5
                or not -.1 <= sim-seconds(self.odom.header.stamp) < .3):
            decision = Decision('INPUT_STALE', 0., 'STOP')
        else:
            decision = self.decide(sim)
        self.phase_pub.publish(String(data=decision.phase))
        self.target_pub.publish(Float32(data=decision.speed*3.6))
        if self.last_phase != decision.phase:
            self.get_logger().info(f'MOCK {decision.phase}: target={decision.speed*3.6:.1f} km/h')
            self.last_phase = decision.phase
        if not decision.publish:
            return  # Deliberate dropout; do not conceal it by publishing STOP.
        plan = Planning()
        plan.header.stamp, plan.header.frame_id = now.to_msg(), 'map'
        self.sequence += 1
        plan.plan_id = self.sequence
        plan.source_perception_id = 0  # No perception node is used in this test.
        plan.valid = True
        plan.valid_for = Duration(nanosec=250_000_000)
        plan.mode = getattr(Planning, decision.mode)
        plan.target_speed_mps = decision.speed
        plan.emergency_stop = decision.mode == 'EMERGENCY_BRAKE'
        plan.reason = 'MOCK decision: ' + decision.phase
        plan.target_path.header = plan.header
        if self.trial.position is not None and plan.mode not in (Planning.STOP, Planning.EMERGENCY_BRAKE):
            i = self.trial.position.index
            plan.target_path.poses = self.route.poses[max(0, i-3):i+81]
        self.pub.publish(plan)


def main(args=None):
    rclpy.init(args=args)
    node = TeamPlanner()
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
