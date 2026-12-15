"""Replay recorded camera messages on isolated domain 73, without CARLA."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

from .camera_data import messages, read_jsonl, rotation_quaternion


def main():
    parser = argparse.ArgumentParser(description='Replay front-camera dataset; no /planning or /control output')
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--rate', type=float, default=1.)
    args = parser.parse_args()
    if not .1 <= args.rate <= 2:
        parser.error('Use playback rate 0.1..2')
    if os.environ.get('ROS_DOMAIN_ID') != '73' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        parser.error('Use replay_front_camera.sh: playback is restricted to domain 73 / localhost')
    front = args.run_dir/'front_camera'
    metadata = json.loads((front/'calibration.json').read_text())
    frames = read_jsonl(front/'frames.jsonl')
    if not frames:
        parser.error('No recorded images')
    rclpy.init(args=[])
    node = Node('pp_recorded_camera')
    image_pub = node.create_publisher(Image, '/sensors/front/image_raw', qos_profile_sensor_data)
    info_pub = node.create_publisher(CameraInfo, '/sensors/front/camera_info', qos_profile_sensor_data)
    clock_pub = node.create_publisher(Clock, '/clock', 10)
    tf_pub = node.create_publisher(TFMessage, '/tf_static',
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    transform = metadata['T_base_link_from_optical']
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'base_link', metadata['frame_id']
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = [r[3] for r in transform[:3]]
    q = rotation_quaternion(transform)
    tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
    try:
        tf_pub.publish(TFMessage(transforms=[tf]))
        # Discovery lead-in; all message stamps still use original acquisition times.
        started = time.monotonic()+1
        first = frames[0]['timestamp']
        for i, row in enumerate(frames):
            due = started+(row['timestamp']-first)/args.rate
            while time.monotonic() < due:
                rclpy.spin_once(node, timeout_sec=max(0., min(.05, due-time.monotonic())))
            bgr = cv2.imread(str(front/row['file']))
            if bgr is None or bgr.shape != (metadata['height'], metadata['width'], 3):
                raise ValueError(f'Missing or invalid image: {row["file"]}')
            image, info = messages(bgr, row['timestamp'], metadata)
            clock_pub.publish(Clock(clock=image.header.stamp))
            info_pub.publish(info)
            image_pub.publish(image)
            if i % 100 == 0:
                print(f'Replayed {i+1}/{len(frames)} frames on domain 73', flush=True)
        rclpy.spin_once(node, timeout_sec=.2)
        print('Playback complete. Vehicle ground truth was not published.', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
