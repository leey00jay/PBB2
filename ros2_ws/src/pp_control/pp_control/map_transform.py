import math


def quaternion_to_yaw(qx, qy, qz, qw):

    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)

    return math.atan2(siny, cosy)


def vehicle_to_map(path, ego_x, ego_y, yaw):

    map_path = []

    c = math.cos(yaw)
    s = math.sin(yaw)

    for x, y in path:

        map_x = ego_x + x * c - y * s
        map_y = ego_y + x * s + y * c

        map_path.append([map_x, map_y])

    return map_path


def transform_with_odometry(path, odom):

    position = odom.pose.pose.position
    orientation = odom.pose.pose.orientation

    yaw = quaternion_to_yaw(
        orientation.x,
        orientation.y,
        orientation.z,
        orientation.w
    )

    return vehicle_to_map(
        path,
        position.x,
        position.y,
        yaw
    )

