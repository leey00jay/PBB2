"""CARLA(왼손 좌표) -> ROS(오른손 좌표) 변환. CARLA 없이 시험 가능한 순수 함수."""
import math

import numpy as np

# y축 뒤집기 (CARLA y 오른쪽 -> ROS y 왼쪽)
FLIP = np.diag([1.0, -1.0, 1.0, 1.0])


def to_map_xyz(x, y, z):
    return x, -y, z


def yaw_to_map(carla_yaw_deg):
    a = -math.radians(carla_yaw_deg)
    return math.atan2(math.sin(a), math.cos(a))


def yaw_to_carla(map_yaw_rad):
    return -math.degrees(map_yaw_rad)


def carla_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    """CARLA Transform.get_matrix()와 같은 3x3 회전 (CARLA 좌표)."""
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr]])


def map_matrix(carla_matrix4):
    """CARLA 4x4 변환 -> map 4x4 변환."""
    return FLIP @ np.asarray(carla_matrix4, dtype=float) @ FLIP


def quaternion_from_matrix(m):
    """3x3 회전행렬 -> (x, y, z, w)."""
    r = np.asarray(m, dtype=float)[:3, :3]
    q = np.zeros(4)
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(1 + tr) * 2
        q[:] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + r[i, i] - r[j, j] - r[k, k]) * 2
        q[i] = s / 4
        q[j] = (r[j, i] + r[i, j]) / s
        q[k] = (r[k, i] + r[i, k]) / s
        q[3] = (r[k, j] - r[j, k]) / s
    return (q / np.linalg.norm(q)).tolist()


def pose_to_map(x, y, z, roll_deg, pitch_deg, yaw_deg):
    """CARLA 자세 -> map 위치 (x,y,z)와 쿼터니언 (x,y,z,w)."""
    r = FLIP[:3, :3] @ carla_rotation_matrix(roll_deg, pitch_deg, yaw_deg) @ FLIP[:3, :3]
    return (x, -y, z), quaternion_from_matrix(r)


def velocity_to_base(vx, vy, vz, map_yaw):
    """CARLA 세계 속도 -> base_link 속도 (평면 근사: yaw만 사용)."""
    mx, my = vx, -vy
    c, s = math.cos(map_yaw), math.sin(map_yaw)
    return c * mx + s * my, -s * mx + c * my, vz


def angular_z_to_ros(carla_wz_deg_s):
    """CARLA 액터 각속도 z(도/초, 오른쪽 회전 +) -> ROS(rad/s, 왼쪽 회전 +)."""
    return -math.radians(carla_wz_deg_s)


def imu_to_ros(accel, gyro):
    """CARLA IMU (가속도 m/s², 자이로 rad/s, CARLA 축) -> ROS base_link.

    가속도는 벡터라 y만 뒤집고, 각속도는 축 벡터라 x, z를 뒤집는다.
    """
    ax, ay, az = accel
    gx, gy, gz = gyro
    return (ax, -ay, az), (-gx, gy, -gz)


def lidar_to_base(raw, mount_xyz=(0.0, 0.0, 0.0)):
    """CARLA 라이다 Nx4 (x 앞, y 오른쪽, z 위, intensity), 회전 없는 장착 -> base_link Nx4."""
    pts = np.asarray(raw, dtype=np.float32).reshape(-1, 4)
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0] + mount_xyz[0]
    out[:, 1] = -(pts[:, 1] + mount_xyz[1])
    out[:, 2] = pts[:, 2] + mount_xyz[2]
    out[:, 3] = pts[:, 3]
    return out


def base_to_map_points(points_xy, x, y, yaw):
    """base_link 평면 점 -> map."""
    p = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]])


def map_to_base_points(points_xy, x, y, yaw):
    p = np.asarray(points_xy, dtype=float).reshape(-1, 2) - [x, y]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]])


def optical_pose(cfg):
    """센서 장착값 -> base_link 기준 광학 좌표(x 오른쪽, y 아래, z 앞)의 위치와 쿼터니언."""
    flip = np.diag([1.0, -1.0, 1.0])
    r_mount = flip @ carla_rotation_matrix(cfg.get('roll_deg', 0.0), cfg.get('pitch_deg', 0.0),
                                           -cfg.get('yaw_deg', 0.0)) @ flip
    body_from_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    xyz = (cfg['x_m'], cfg.get('y_m', 0.0), cfg['z_m'])
    return xyz, quaternion_from_matrix(r_mount @ body_from_optical)
