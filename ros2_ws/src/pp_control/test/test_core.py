import math
from copy import deepcopy

from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Control, Planning
import pytest

from pp_control.core import compute_control, validate_command
from pp_control.run_demo import evaluate


def inputs():
    odom = Odometry()
    odom.header.stamp = Time(sec=10)
    odom.header.frame_id = 'map'
    odom.child_frame_id = 'base_link'
    odom.pose.pose.orientation.w = 1.0
    plan = Planning()
    plan.header = deepcopy(odom.header)
    plan.valid = True
    plan.valid_for = Duration(nanosec=250_000_000)
    plan.mode = Planning.FOLLOW
    plan.target_speed_mps = 2.0
    plan.target_path.header = deepcopy(odom.header)
    for x in range(0, 25, 2):
        pose = PoseStamped()
        pose.header = deepcopy(odom.header)
        pose.pose.position.x = float(x)
        pose.pose.orientation.w = 1.0
        plan.target_path.poses.append(pose)
    return plan, odom


def run(plan, odom, **kwargs):
    options = dict(now_sim=10.1, plan_received=20.0, odom_received=20.0, now_wall=20.1)
    options.update(kwargs)
    return compute_control(plan, odom, **options)


def test_drive_and_slow_down_never_use_both_pedals():
    plan, odom = inputs()
    throttle, brake, steer, reason = run(plan, odom)
    assert 0 < throttle <= .35 and brake == 0 and steer == 0 and reason == 'tracking'
    odom.twist.twist.linear.x = 2.5
    throttle, brake, _, reason = run(plan, odom)
    assert throttle == 0 and brake > 0 and reason == 'tracking_slowdown'


@pytest.mark.parametrize('mode', [Planning.STOP, Planning.EMERGENCY_BRAKE, Planning.MINIMAL_RISK_STOP])
def test_stop_does_not_require_path(mode):
    plan, odom = inputs()
    plan.mode = mode
    plan.target_path.poses.clear()
    assert run(plan, odom)[:3] == (0, 1, 0)


def test_emergency_flag_does_not_require_path():
    plan, odom = inputs()
    plan.emergency_stop = True
    plan.target_path.poses.clear()
    assert run(plan, odom) == (0, 1, 0, 'planning_emergency_stop')


def test_stale_plan_brakes_with_fresh_odometry():
    plan, odom = inputs()
    odom.header.stamp = Time(sec=11)
    assert run(plan, odom, now_sim=11.0)[3] == 'planning_expired'


def test_wall_watchdog_brakes_even_if_simulation_clock_pauses():
    plan, odom = inputs()
    assert run(plan, odom, now_wall=21, odom_received=21)[3] == 'planning_wall_timeout'


@pytest.mark.parametrize('failure', ['nan_speed', 'negative_speed', 'excess_speed', 'empty_path',
    'nan_path', 'wrong_frame', 'wrong_velocity_frame', 'invalid_orientation', 'invalid_plan'])
def test_invalid_input_cannot_accelerate(failure):
    plan, odom = inputs()
    if failure == 'nan_speed': plan.target_speed_mps = math.nan
    elif failure == 'negative_speed': plan.target_speed_mps = -1.0
    elif failure == 'excess_speed': plan.target_speed_mps = 20.0
    elif failure == 'empty_path': plan.target_path.poses.clear()
    elif failure == 'nan_path': plan.target_path.poses[1].pose.position.x = math.nan
    elif failure == 'wrong_frame': plan.target_path.header.frame_id = 'camera'
    elif failure == 'wrong_velocity_frame': odom.child_frame_id = 'map'
    elif failure == 'invalid_orientation': odom.pose.pose.orientation.w = 0.0
    elif failure == 'invalid_plan': plan.valid = False
    assert run(plan, odom)[:3] == (0, 1, 0)


def test_ros_left_path_produces_carla_negative_steer():
    plan, odom = inputs()
    for pose in plan.target_path.poses:
        pose.pose.position.y = 1.0
    assert run(plan, odom)[2] < 0
    for pose in plan.target_path.poses:
        pose.pose.position.y = -1.0
    assert run(plan, odom)[2] > 0


def test_steering_experiment_releases_old_cap_but_bounds_both_turn_directions():
    plan, odom = inputs()
    plan.target_speed_mps = odom.twist.twist.linear.x = 50/3.6
    for pose in plan.target_path.poses:
        pose.pose.position.y = .12*pose.pose.position.x**2
    settings = dict(wheelbase=2.86, max_steer_angle=math.radians(70), max_speed=65/3.6,
                    town_tracking=True, steering_curve=[[0., 1.], [50., .82]])
    old = run(plan, odom, **settings)
    new = run(plan, odom, steering_limit_deg=12., **settings)
    to_degrees = 70*.82
    assert 2 < abs(old[2])*to_degrees < 2.3
    assert abs(new[2])*to_degrees == pytest.approx(12.)
    assert new[2] < 0
    for pose in plan.target_path.poses:
        pose.pose.position.y *= -1
    assert run(plan, odom, steering_limit_deg=12., **settings)[2] == pytest.approx(-new[2])
    plan.emergency_stop = True
    assert run(plan, odom, steering_limit_deg=12., **settings)[:3] == (0, 1, 0)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1., .5, 16.])
def test_invalid_experimental_steering_limit_stops(value):
    plan, odom = inputs()
    assert run(plan, odom, steering_limit_deg=value) == (0, 1, 0, 'invalid_steering_limit')


def test_stop_target_prevents_acceleration_at_stop_point():
    plan, odom = inputs()
    plan.stop_target_valid = True
    plan.stop_target.x = .5
    assert run(plan, odom) == (0, 1, 0, 'at_stop_target')


def test_stale_odometry_cannot_drive():
    plan, odom = inputs()
    assert run(plan, odom, odom_received=19)[3] == 'odometry_missing_or_stale'


@pytest.mark.parametrize('fault', ['invalid', 'expired', 'wall_timeout', 'future', 'zero_ttl',
    'nan_steer', 'both_pedals', 'throttle_range', 'reverse', 'moving_hand_brake', 'frame'])
def test_bridge_command_gate(fault):
    command = Control()
    command.valid = True
    command.header.stamp = Time(sec=10)
    command.header.frame_id = 'base_link'
    command.valid_for = Duration(nanosec=200_000_000)
    command.throttle = .2
    assert validate_command(command, 10.1, 20, 20.1, 1) == ''
    now_sim, received, now_wall = 10.1, 20, 20.1
    if fault == 'invalid': command.valid = False
    elif fault == 'expired': now_sim = 10.3
    elif fault == 'wall_timeout': now_wall = 21
    elif fault == 'future': command.header.stamp.sec = 11
    elif fault == 'zero_ttl': command.valid_for.nanosec = 0
    elif fault == 'nan_steer': command.steer = math.nan
    elif fault == 'both_pedals': command.brake = .3
    elif fault == 'throttle_range': command.throttle = 1.1
    elif fault == 'reverse': command.reverse = True
    elif fault == 'moving_hand_brake': command.hand_brake = True
    elif fault == 'frame': command.header.frame_id = 'map'
    assert validate_command(command, now_sim, received, now_wall, 1)


def test_missing_command_and_empty_telemetry_do_not_pass():
    assert validate_command(None, 1, None, 1, 1) == 'command_missing'
    assert not all(evaluate([]).values())
