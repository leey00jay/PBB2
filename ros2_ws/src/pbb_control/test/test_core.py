import math
import pytest

from pbb_control.core import compute_control, validate_command, command_flags
from pbb_control.longitudinal import SpeedPI
from samples import Obj, Planning, inputs, stamp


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
    odom.header.stamp = stamp(11)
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
    command = Obj(header=Obj(), brake=0., steer=0., reverse=False, hand_brake=False)
    command.valid = True
    command.header.stamp = stamp(10)
    command.header.frame_id = 'base_link'
    command.valid_for = stamp(.2)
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


def test_missing_command():
    assert validate_command(None, 1, None, 1, 1) == 'command_missing'


@pytest.mark.parametrize('speed,limit,ok', [(9., 9., True), (9.01, 9., False),
                                            (14., 14., True), (14., 14.1, False)])
def test_speed_range(speed, limit, ok):
    plan, odom = inputs(target=speed)
    result = run(plan, odom, max_speed=limit)
    assert (result[0] > 0) == ok
    assert result[1] == (0 if ok else 1)


def test_path_distance_and_freshness_boundaries():
    plan, odom = inputs()
    assert run(plan, odom)[0] > 0
    assert run(plan, odom, now_sim=10.3)[3] == 'odometry_expired'
    odom.header.stamp = stamp(10.3)
    assert run(plan, odom, now_sim=10.3)[3] == 'planning_expired'
    for start in (3., 3.01, 4.9):
        plan, odom = inputs(path=[(start, 0.), (6., 0.)])
        assert (run(plan, odom)[3] == 'path_too_far') == (start > 3.)


@pytest.mark.parametrize('horn,hazard', [(False, True), (True, False), (True, True)])
def test_flags_and_emergency_priority(horn, hazard):
    plan, odom = inputs()
    plan.horn, plan.hazard_lights = horn, hazard
    assert command_flags(plan, run(plan, odom)[3]) == (False, hazard, horn)
    plan.emergency_stop = True
    plan.target_speed_mps = math.nan
    result = run(plan, odom)
    assert result[:3] == (0., 1., 0.)
    assert command_flags(plan, result[3]) == (True, hazard, horn)
    plan.hazard_lights = False
    assert command_flags(plan, 'planning_expired') == (True, True, False)


def test_stop_approach_and_hold():
    for mode, margin in [(Planning.STOP, 3.2), (Planning.MINIMAL_RISK_STOP, .8)]:
        plan, odom = inputs(speed=6., target=8.)
        plan.stop_target_valid = True
        plan.mode = mode
        plan.stop_target.x = margin + 3.
        details = {}
        assert run(plan, odom, details=details)[1] > 0
        assert details['target_speed_mps'] == pytest.approx(math.sqrt(2*1.1*3))
        plan.stop_target.x = margin
        assert run(plan, odom)[:3] == (0, 1, 0)
        plan.stop_target.x = 20.
        plan.target_speed_mps = 0.
        assert run(plan, odom)[:3] == (0, 1, 0)


def test_straight_30_and_red_light():
    pi = SpeedPI()
    x = v = 0.
    speeds = []
    for i in range(360):
        t = i*.05
        plan, odom = inputs(t, v, x, target=30/3.6)
        if i == 180:
            line = x + 30.
        if i >= 180:
            plan.mode, plan.stop_target_valid = plan.STOP, True
            plan.stop_target.x = line
        gas, brake, steer, _ = compute_control(plan, odom, t, t, t, t, speed_controller=pi)
        assert gas*brake == steer == 0
        v = max(0., v + .05*(4*gas - 8*brake - .03*v))
        speeds.append(v)
        x += .05*v
    assert max(abs(v-30/3.6) for v in speeds[150:180]) < .5
    assert v == 0 and 2.6 < line-x < 4.


@pytest.mark.parametrize('turn', [-1, 1])
def test_curve_speed_and_steering_cap(turn):
    # 반경 20 m에서 계획 속도 sqrt(2R), 과속이면 2.5 m/s² 조향 한도.
    radius = 20.
    path = [(radius*math.sin(i/radius), turn*radius*(1-math.cos(i/radius)))
            for i in range(-2, 31)]
    for v in (30/3.6, math.sqrt(2*radius)):
        plan, odom = inputs(speed=v, target=math.sqrt(2*radius), path=path)
        details = {}
        gas, brake, steer, _ = run(plan, odom, details=details, wheelbase=2.86,
                                 max_steer_angle=1.22, steering_curve=[[0., 1.], [60., .8]])
        assert turn*steer < 0
        ay = v*v*math.tan(abs(steer)*1.22*(1-v*3.6/300))/2.86
        assert ay <= 2.50001
        if v > 8:
            assert gas == .15 and brake == 0 and details['lookahead_m'] == pytest.approx(7.16667)
        else:
            assert brake == 0 and 1 < ay < 2.5
