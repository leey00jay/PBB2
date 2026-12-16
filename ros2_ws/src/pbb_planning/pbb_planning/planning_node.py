import json
import math
import os
from pathlib import Path

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Perception, Planning
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .hdmap import load_route
from .planner import Planner, Pose
from .planning_log import plan_line
from .observations import seconds, heading


def message(plan, stamp, plan_id, source_id):
    msg = Planning()
    msg.header.frame_id = 'map'
    msg.header.stamp = stamp
    msg.plan_id = plan_id
    msg.source_perception_id = source_id
    msg.valid = True
    msg.valid_for.nanosec = 300000000
    msg.mode = int(plan.mode)
    msg.target_speed_mps = float(plan.speed)
    msg.target_path.header = msg.header
    for i, xyz in enumerate(plan.path):
        p = PoseStamped()
        p.header = msg.header
        p.pose.position.x, p.pose.position.y, p.pose.position.z = xyz
        a, b = plan.path[max(0, i-1)], plan.path[min(i+1, len(plan.path)-1)]
        half = .5*math.atan2(b[1]-a[1], b[0]-a[0])
        p.pose.orientation.z = math.sin(half)
        p.pose.orientation.w = math.cos(half)
        msg.target_path.poses.append(p)
    if plan.stop is not None:
        msg.stop_target_valid = True
        msg.stop_target.x, msg.stop_target.y, msg.stop_target.z = map(float, plan.stop)
    msg.reason = plan.reason
    msg.emergency_stop = plan.emergency
    msg.hazard_lights = plan.hazards
    msg.turn_signal = int(plan.turn_signal)
    msg.horn = plan.horn
    msg.path_source = plan.source
    return msg


class PlanningNode(Node):
    def __init__(self):
        super().__init__('pbb_planning')
        config = Path(self.declare_parameter('project_dir', os.getcwd()).value) / 'config'
        settings = json.loads((config / 'planning.json').read_text())
        speed = float(self.declare_parameter(
            'normal_speed_kmh', settings['normal_speed_kmh'],
            ParameterDescriptor(dynamic_typing=True)).value)
        if not (config / 'route.json').exists():
            self.get_logger().warning('임시 지도 경로 사용')
        map_only = self.declare_parameter("map_only", False).value
        self.planner = Planner(load_route(config, settings["xodr"]), speed, map_only,
                               return_signal_s=settings['return_signal_s'])
        self.plan_id = 0
        self.pub = self.create_publisher(Planning, '/planning', 1)
        self.create_subscription(Odometry, '/localization/odometry', self.odometry,
                                 qos_profile_sensor_data)
        self.create_subscription(Perception, '/perception', self.planner.on_perception, 1)
        self.log_file = None
        if os.getenv('PBB_RUN_DIR'):
            dest = Path(os.environ['PBB_RUN_DIR'])
            try:
                dest.mkdir(exist_ok=True, parents=True)
                self.log_file = (dest / 'planning.jsonl').open('a', buffering=1)
            except OSError as exc:
                self.get_logger().warning(f'판단 기록을 열 수 없습니다. {exc}')
        self.create_timer(.05, self.tick)

    def odometry(self, msg):
        if msg.header.frame_id != 'map' or msg.child_frame_id != 'base_link':
            return
        p, v = msg.pose.pose, msg.twist.twist.linear
        q = p.orientation
        if not .99 <= math.hypot(q.w, q.x, q.y, q.z) <= 1.01:
            return
        if all(map(math.isfinite, (p.position.x, p.position.y, v.x, v.y))):
            self.planner.on_pose(Pose(seconds(msg.header.stamp), p.position.x, p.position.y,
                                      heading(q), math.hypot(v.x, v.y)))

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        now = seconds(stamp)
        plan = self.planner.step(now)
        self.plan_id += 1
        source_id = (0 if self.planner.map_only
                     else getattr(self.planner.perception, 'sequence_id', 0))
        self.pub.publish(message(plan, stamp, self.plan_id, source_id))
        if self.log_file:
            try:
                self.log_file.write(plan_line(self.planner, plan, now, self.plan_id, source_id))
            except Exception as exc:
                # 기록만 실패한 경우 다음 틱의 판단과 발행은 계속한다.
                self.get_logger().warning(f'판단 기록 실패. {exc}', once=True)


def main():
    rclpy.init()
    node = PlanningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.log_file:
            try:
                node.log_file.close()
            except OSError as exc:
                node.get_logger().warning(f'판단 기록 닫기 실패. {exc}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
