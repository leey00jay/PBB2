# 좌표 변환 시험 (서버 없이)
import math

import numpy as np
import pytest

from pbb_world import convert as cv


def test_yaw_map_sign():
    # CARLA yaw +90(오른쪽으로 돈 방향 = CARLA +y) -> map -90도
    assert math.isclose(cv.yaw_to_map(90.0), -math.pi / 2)
    assert math.isclose(cv.yaw_to_carla(cv.yaw_to_map(37.0)), 37.0)


def test_rotation_matches_carla():
    carla = pytest.importorskip('carla')
    for r, p, y in [(0, 0, 0), (5, -10, 30), (-3, 7, -120), (0, 0, 179)]:
        tf = carla.Transform(carla.Location(1, 2, 3), carla.Rotation(pitch=p, yaw=y, roll=r))
        m = np.array(tf.get_matrix())[:3, :3]
        assert np.allclose(m, cv.carla_rotation_matrix(r, p, y), atol=1e-5)


def test_pose_quaternion_yaw():
    (x, y, z), q = cv.pose_to_map(10, 20, 1, 0, 0, 90)
    assert (x, y, z) == (10, -20, 1)
    yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    assert math.isclose(yaw, -math.pi / 2, abs_tol=1e-6)


def test_lidar_right_side_is_negative_y():
    # CARLA 센서 기준 오른쪽(+y) 3m 점 -> base_link y=-3, 장착 높이 더함
    raw = np.array([[5.0, 3.0, -1.0, 0.5]], dtype=np.float32)
    out = cv.lidar_to_base(raw, (0.0, 0.0, 2.2))
    assert np.allclose(out[0], [5.0, -3.0, 1.2, 0.5])


def test_imu_left_turn_positive_z():
    # CARLA 자이로 z 음수 = 왼쪽 회전 -> ROS z 양수, 가속도 y(왼쪽 구심) 부호 뒤집힘
    accel, gyro = cv.imu_to_ros((0.1, -1.5, 9.8), (0.0, 0.0, -0.2))
    assert gyro[2] == pytest.approx(0.2)
    assert accel[1] == pytest.approx(1.5)
    assert accel[2] == pytest.approx(9.8)


def test_angular_z():
    assert cv.angular_z_to_ros(-10.0) == pytest.approx(math.radians(10.0))


def test_velocity_to_base():
    # map yaw 90도(북쪽)로 달리는 차, CARLA 속도 (0, -5) = map (0, +5)
    vx, vy, vz = cv.velocity_to_base(0.0, -5.0, 0.0, math.pi / 2)
    assert vx == pytest.approx(5.0) and vy == pytest.approx(0.0, abs=1e-9)


def test_base_map_roundtrip():
    pts = np.array([[3.0, 1.0], [-2.0, 4.0]])
    m = cv.base_to_map_points(pts, 10, -5, 0.7)
    assert np.allclose(cv.map_to_base_points(m, 10, -5, 0.7), pts)


def test_front_optical_tf():
    cfg = {'x_m': 1.6, 'z_m': 1.7, 'pitch_deg': 0.0, 'yaw_deg': 0.0}
    xyz, (x, y, z, w) = cv.optical_pose(cfg)
    assert xyz == (1.6, 0.0, 1.7)
    # 광학 z(앞) -> base x
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(r @ [0, 0, 1], [1, 0, 0], atol=1e-6)
    assert np.allclose(r @ [1, 0, 0], [0, -1, 0], atol=1e-6)
    assert np.allclose(r @ [0, 1, 0], [0, 0, -1], atol=1e-6)
