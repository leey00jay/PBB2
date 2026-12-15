import sys
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from pp_interfaces.msg import Perception

from .camera_projection import CameraProjection

ROOT = Path.home() / "PBB2"

sys.path.insert(
    0, str(ROOT / "PBB2_OpenCV_lane_prototype")
)

sys.path.insert(
    0, str(ROOT / "src/pbb_decision/pbb_decision")
)

from lane_viewer import PaintDetector
from lane_planner import LanePlanner


def main():

    rclpy.init()
    node = Node("replay_lane_perception")

    perception_pub = node.create_publisher(
        Perception, "/perception", 1
    )

    odom_pub = node.create_publisher(
        Odometry, "/localization/odometry", 1
    )

    clock_pub = node.create_publisher(
        Clock, "/clock", 10
    )

    config = json.loads(
        (ROOT / "camera_front.json").read_text()
    )

    detector = PaintDetector()
    planner = LanePlanner()
    projection = CameraProjection(config)

    folder = ROOT / "test_data/front_camera/images"
    images = sorted(folder.glob("*.png"))

    if not images:
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit("No images found")

    print("TOTAL FRAMES:", len(images))

    cv2.setNumThreads(1)

    start = time.monotonic()

    try:

        for i, image_path in enumerate(images):

            if not rclpy.ok():
                break

            frame = cv2.imread(str(image_path))

            if frame is None:
                continue

            frame = cv2.resize(frame, (960, 540))

            output, segments, mask = detector.render(frame)

            result = planner.plan(segments)

            ground_path = projection.project_path(
                result["path"]
            )

            valid = (
                result["path_valid"]
                and len(ground_path) >= 5
            )

            # 테스트용 시뮬레이션 시간
            t = 10.0 + time.monotonic() - start
            ns = int(t * 1e9)

            clock = Clock()
            clock.clock.sec = ns // 1000000000
            clock.clock.nanosec = ns % 1000000000

            clock_pub.publish(clock)

            # 테스트용 고정 차량 위치
            odom = Odometry()
            odom.header.stamp = clock.clock
            odom.header.frame_id = "map"
            odom.child_frame_id = "base_link"
            odom.pose.pose.orientation.w = 1.0

            odom_pub.publish(odom)

            # 인지 메시지 생성
            msg = Perception()

            msg.header = odom.header
            msg.sequence_id = i + 1

            msg.lane.header.stamp = clock.clock
            msg.lane.header.frame_id = "base_link"

            msg.lane.source = "camera"
            msg.lane.valid = bool(valid)

            if valid:

                if result["state"] == "NORMAL":
                    msg.lane.confidence = 0.9
                else:
                    msg.lane.confidence = 0.5

                for x, y in ground_path:

                    p = Point()
                    p.x = float(x)
                    p.y = float(y)

                    msg.lane.centerline.append(p)

                points = np.asarray(
                    result["path"],
                    dtype=np.int32
                )

                cv2.polylines(
                    output,
                    [points],
                    False,
                    (0, 165, 255),
                    4
                )

            else:

                msg.lane.confidence = 0.0

            perception_pub.publish(msg)

            color = (
                (0, 255, 0) if valid
                else (0, 0, 255)
            )

            cv2.putText(
                output,
                f"STATE: {result['state']}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                output,
                f"FRAME: {i+1}/{len(images)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            print(
                f"FRAME {i+1}: "
                f"{result['state']} "
                f"VALID={valid} "
                f"POINTS={len(ground_path)}",
                flush=True
            )

            cv2.imshow(
                "PBB2 ROS2 Lane Replay",
                output
            )

            if cv2.waitKey(100) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:

        cv2.destroyAllWindows()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
