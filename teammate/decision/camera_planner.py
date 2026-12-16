import math
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.clock import Clock, ClockType

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Perception, Planning

from .map_transform import transform_with_odometry


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class CameraPlanner(Node):

    def __init__(self):

        super().__init__(
            "pp_camera_planner",
            parameter_overrides=[
                Parameter("use_sim_time", value=True)
            ]
        )

        self.perception = None
        self.odom = None

        self.perception_received = None
        self.odom_received = None

        self.declare_parameter("offline_bridge", False)
        self.plan_id = 0

        self.publisher = self.create_publisher(
            Planning, "/planning", 1
        )

        self.perception_sub = self.create_subscription(
            Perception,
            "/perception",
            self.on_perception,
            1
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/localization/odometry",
            self.on_odom,
            1
        )

        self.timer = self.create_timer(
            0.05,
            self.step,
            clock=Clock(
                clock_type=ClockType.STEADY_TIME
            )
        )

        self.get_logger().info("Camera Planner Ready")

    def on_perception(self, msg):

        self.perception = msg
        self.perception_received = time.monotonic()

    def on_odom(self, msg):

        self.odom = msg
        self.odom_received = time.monotonic()

    def create_plan(self):

        now = self.get_clock().now()

        plan = Planning()

        self.plan_id += 1

        plan.plan_id = self.plan_id
        plan.header.stamp = now.to_msg()
        plan.header.frame_id = "map"

        plan.target_path.header = plan.header

        plan.valid = True
        plan.valid_for = Duration(
            nanosec=250000000
        )

        plan.mode = Planning.EMERGENCY_BRAKE
        plan.target_speed_mps = 0.0
        plan.emergency_stop = True

        return plan

    def publish_stop(self, plan, reason):

        plan.reason = reason
        self.publisher.publish(plan)

    def step(self):

        plan = self.create_plan()

        now = stamp_seconds(plan.header.stamp)
        wall = time.monotonic()

        if now <= 0:
            return

        # 인지 또는 차량 위치 데이터 없음
        if self.perception is None or self.odom is None:

            self.publish_stop(
                plan, "WAITING_FOR_INPUT"
            )
            return

        plan.source_perception_id = (
            self.perception.sequence_id
        )

        # 데이터 수신 중단 확인
        if (
            wall - self.perception_received > 0.5
            or wall - self.odom_received > 0.5
        ):

            self.publish_stop(
                plan, "INPUT_TIMEOUT"
            )
            return

        lane = self.perception.lane

        lane_time = stamp_seconds(
            lane.header.stamp
        )

        odom_time = stamp_seconds(
            self.odom.header.stamp
        )

        # 오래된 데이터 사용 방지
        if (
            not -0.05 <= now - lane_time < 0.3
            or not -0.05 <= now - odom_time < 0.3
        ):

            self.publish_stop(
                plan, "STALE_INPUT"
            )
            return

        # 좌표계 확인
        if (
            self.odom.header.frame_id != "map"
            or self.odom.child_frame_id != "base_link"
        ):

            self.publish_stop(
                plan, "INVALID_ODOM_FRAME"
            )
            return

        # 카메라 기반 차선만 사용
        if (
            not lane.valid
            or lane.source != "camera"
            or not math.isfinite(lane.confidence)
            or not 0.4 <= lane.confidence <= 1.0
            or len(lane.centerline) < 5
        ):

            self.publish_stop(
                plan, "INVALID_LANE"
            )
            return

        path = [
            [p.x, p.y]
            for p in lane.centerline
        ]

        if not all(
            math.isfinite(v)
            for point in path
            for v in point
        ):

            self.publish_stop(
                plan, "INVALID_PATH"
            )
            return

        # 차량 좌표를 지도 좌표로 변환
        if lane.header.frame_id == "base_link":

            if abs(lane_time - odom_time) > 0.05:

                self.publish_stop(
                    plan, "TIME_MISMATCH"
                )
                return

            path = transform_with_odometry(
                path, self.odom
            )

        elif lane.header.frame_id != "map":

            self.publish_stop(
                plan, "INVALID_FRAME"
            )
            return

        if not all(
            math.isfinite(v)
            for point in path
            for v in point
        ):

            self.publish_stop(
                plan, "INVALID_MAP_PATH"
            )
            return


        # Offline replay only: near-field path connection
        ego = self.odom.pose.pose.position
        q = self.odom.pose.pose.orientation

        ego_yaw = math.atan2(
            2.0 * (q.w*q.z + q.x*q.y),
            1.0 - 2.0 * (q.y*q.y + q.z*q.z)
        )

        dx = path[0][0] - ego.x
        dy = path[0][1] - ego.y

        distance = math.hypot(dx, dy)

        forward = (
            dx * math.cos(ego_yaw)
            + dy * math.sin(ego_yaw)
        )

        lateral = (
            -dx * math.sin(ego_yaw)
            + dy * math.cos(ego_yaw)
        )

        if distance > 3.0:

            if not self.get_parameter(
                "offline_bridge"
            ).value:
                self.publish_stop(plan, "NEAR_PATH_MISSING")
                return

            if not (
                3.0 < distance <= 7.0
                and forward > 0
                and abs(lateral) <= 1.0
            ):
                self.publish_stop(plan, "UNSAFE_PATH_GAP")
                return

            prefix = []

            for ratio in (0.2, 0.4, 0.6, 0.8):
                prefix.append([
                    ego.x + ratio * dx,
                    ego.y + ratio * dy
                ])

            path = prefix + path

        # 정상 경로 메시지 생성
        for i, (x, y) in enumerate(path):

            pose = PoseStamped()
            pose.header = plan.header

            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)

            a = path[max(0, i - 1)]
            b = path[min(len(path) - 1, i + 1)]

            yaw = math.atan2(
                b[1] - a[1],
                b[0] - a[0]
            )

            pose.pose.orientation.z = math.sin(yaw / 2)
            pose.pose.orientation.w = math.cos(yaw / 2)

            plan.target_path.poses.append(pose)

        # 신뢰도 기반 저속 주행 판단
        if lane.confidence >= 0.7:

            plan.mode = Planning.FOLLOW
            plan.target_speed_mps = 2.0
            plan.reason = "LANE_FOLLOW_TEST"

        else:

            plan.mode = Planning.CAUTIOUS
            plan.target_speed_mps = 1.0
            plan.reason = "LOW_CONFIDENCE"

        plan.emergency_stop = False

        self.publisher.publish(plan)


def main(args=None):

    rclpy.init(args=args)

    node = CameraPlanner()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
