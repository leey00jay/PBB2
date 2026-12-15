from time import monotonic

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32


class DecisionNode(Node):
    def __init__(self):
        super().__init__('pbb_decision')
        self.path_valid = False
        self.last_input = float('-inf')
        self.speed_pub = self.create_publisher(Float32, '/decision/target_speed', 10)
        self.path_sub = self.create_subscription(
            Bool, '/perception/path_valid', self.on_path_valid, 10
        )
        self.timer = self.create_timer(0.1, self.publish_speed)

    def on_path_valid(self, msg):
        self.path_valid = msg.data
        self.last_input = monotonic()

    def publish_speed(self):
        fresh = monotonic() - self.last_input < 1.0
        speed = 5.0 if fresh and self.path_valid else 0.0
        self.speed_pub.publish(Float32(data=speed))


def main():
    rclpy.init()
    node = DecisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
