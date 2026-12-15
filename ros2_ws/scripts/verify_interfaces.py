#!/usr/bin/env python3
"""Check generated message serialization and local ROS transport.

Publishes only under a unique /pp_interface_check_<pid>/ namespace.
Never connects to CARLA or publishes on the project's /control topic.
"""

import argparse
import os
import time

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped
from pp_interfaces.msg import (
    Control, Obstacle, Perception, Planning, SensorHealth, TrafficLightState,
)
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.serialization import deserialize_message, serialize_message


def sample_messages():
    perception = Perception()
    perception.header.stamp.sec = 20
    perception.header.frame_id = 'base_link'
    perception.sequence_id = 42
    perception.lane.header.stamp.sec = 19
    perception.lane.header.frame_id = 'base_link'
    perception.lane.valid = True
    perception.lane.source = 'mock'
    perception.lane.confidence = 0.9
    perception.lane.width_m = 3.5
    perception.lane.centerline = [Point(x=2.0), Point(x=5.0)]
    signal = perception.traffic_light
    signal.header.stamp.sec = 18
    signal.header.frame_id = 'front_camera_optical_frame'
    signal.state = TrafficLightState.RED
    signal.valid = True
    signal.relevant_to_ego = True
    signal.confidence = 0.95
    signal.source = 'mock'
    signal.signal_id = 'tracked_7'
    perception.obstacles.header.stamp.sec = 19
    perception.obstacles.header.frame_id = 'base_link'
    perception.obstacles.valid = True
    perception.obstacles.source = 'mock'
    obstacle = Obstacle()
    obstacle.track_id = 3
    obstacle.classification = Obstacle.PEDESTRIAN
    obstacle.pose.position.x = 10.0
    obstacle.pose.orientation.w = 1.0
    obstacle.size_m.x = 0.5
    obstacle.size_m.y = 0.5
    obstacle.size_m.z = 1.8
    obstacle.velocity_valid = True
    obstacle.velocity_mps.y = 1.0
    obstacle.confidence = 0.9
    perception.obstacles.obstacles = [obstacle]
    perception.free_space_valid = True
    perception.free_space_source = 'mock'
    perception.free_space.header.stamp.sec = 19
    perception.free_space.header.frame_id = 'base_link'
    perception.free_space.info.resolution = 0.5
    perception.free_space.info.width = 2
    perception.free_space.info.height = 2
    perception.free_space.info.origin.orientation.w = 1.0
    perception.free_space.data = [-1, 0, 100, 0]
    health = SensorHealth()
    health.sensor_name = 'front_camera'
    health.status = SensorHealth.OK
    health.last_sample_stamp.sec = 18
    perception.sensors = [health]

    planning = Planning()
    planning.header.stamp.sec = 20
    planning.header.frame_id = 'base_link'
    planning.plan_id = 9
    planning.source_perception_id = 42
    planning.valid = True
    planning.valid_for = Duration(nanosec=200_000_000)
    planning.mode = Planning.STOP
    planning.target_path.header = planning.header
    pose = PoseStamped()
    pose.header = planning.header
    pose.pose.position.x = 5.0
    pose.pose.orientation.w = 1.0
    planning.target_path.poses = [pose]
    planning.target_speed_mps = 0.0
    planning.stop_target_valid = True
    planning.stop_target.x = 5.0
    planning.reason = 'MOCK red signal'

    control = Control()
    control.header = planning.header
    control.command_id = 12
    control.source_plan_id = 9
    control.valid = True
    control.valid_for = Duration(nanosec=100_000_000)
    control.brake = 0.4
    control.reason = 'MOCK stop command, transport test only'
    return {'perception': perception, 'planning': planning, 'control': control}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serialization-only', action='store_true')
    args = parser.parse_args()
    messages = sample_messages()
    for name, message in messages.items():
        wire = serialize_message(message)
        decoded = deserialize_message(wire, type(message))
        assert serialize_message(decoded) == wire, f'{name}: wire mismatch'
        print(f'PASS serialization: {name} ({len(wire)} bytes)', flush=True)

    decoded = deserialize_message(serialize_message(messages['perception']), Perception)
    assert (decoded.header.stamp.sec, decoded.lane.header.stamp.sec,
            decoded.traffic_light.header.stamp.sec) == (20, 19, 18)
    assert list(decoded.free_space.data) == [-1, 0, 100, 0]
    assert not Planning().valid and not Control().valid
    print('PASS independent observation timestamps, unknown-space values and invalid defaults',
          flush=True)
    if args.serialization_only:
        return

    rclpy.init()
    executor = SingleThreadedExecutor()
    sender = None
    receiver = None
    try:
        sender = Node('pp_interface_check_sender')
        receiver = Node('pp_interface_check_receiver')
        executor.add_node(sender)
        executor.add_node(receiver)
        received = {}
        namespace = f'/pp_interface_check_{os.getpid()}'
        publishers = {}
        subscriptions = []
        for name, message in messages.items():
            topic = f'{namespace}/{name}'
            publishers[name] = sender.create_publisher(type(message), topic, 1)
            subscriptions.append(receiver.create_subscription(
                type(message), topic,
                lambda incoming, key=name: received.__setitem__(key, incoming), 1))
        deadline = time.monotonic() + 8.0
        while set(received) != set(messages) and time.monotonic() < deadline:
            for name, publisher in publishers.items():
                publisher.publish(messages[name])
            executor.spin_once(timeout_sec=0.05)
        assert set(received) == set(messages), f'Missing topics: {set(messages) - set(received)}'
        for name, original in messages.items():
            assert serialize_message(received[name]) == serialize_message(original), name
            print(f'PASS local pub/sub: {namespace}/{name}', flush=True)
    finally:
        executor.shutdown()
        if receiver is not None:
            receiver.destroy_node()
        if sender is not None:
            sender.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
