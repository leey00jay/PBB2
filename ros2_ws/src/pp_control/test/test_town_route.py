"""Map geometry and synthetic bicycle tests; not CARLA vehicle verification."""
from copy import deepcopy
import csv
import math
from pathlib import Path as FilePath

import carla
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from pp_interfaces.msg import Planning
import pytest

from pp_control.core import compute_control
from pp_control.lateral import (steering_scale, validate_steering_curve,
    CURVE_TARGET_ACCEL_MPS2, STEERING_ACCEL_LIMIT_MPS2)
from pp_control.longitudinal import SpeedPI
from pp_control.town_route import build_town_route, RouteGeometry, TownTrial, evaluate_town_route


@pytest.fixture(scope='module')
def town_points():
    source = FilePath('/home/leey00jae/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD.xodr')
    if not source.exists():
        pytest.skip('Town10HD OpenDRIVE is not installed')
    route = build_town_route(carla.Map('Town10HD', source.read_text()))
    assert len(route) == 501 and min(w.lane_width for w in route) >= 3.2
    return [(w.transform.location.x, -w.transform.location.y) for w in route]


def test_real_town_path_slows_down_before_curves_and_endpoint(town_points):
    route = RouteGeometry(town_points)
    assert 500 < route.length < 530
    bend = next(i for i, k in enumerate(route.curvatures) if abs(k) > .02)
    assert route.speeds[bend]*3.6 < 35
    assert route.speeds[bend-25] < 60/3.6
    assert route.speeds[50] == 60/3.6
    assert route.speeds[-1] == 0
    assert sum(abs(k)*(b-a) for k, a, b in zip(route.curvatures, route.s, route.s[1:])) > math.pi


def test_progress_does_not_jump_to_later_parallel_lane():
    points = [(float(i), 0.0) for i in range(101)]
    points += [(100.0, 1.0)] + [(float(i), 1.0) for i in reversed(range(100))]
    route = RouteGeometry(points)
    position = route.locate(3, .9)
    assert position.progress == pytest.approx(3) and position.cross_track == pytest.approx(.9)
    assert route.locate(2, 0).progress == pytest.approx(3)


def test_corner_request_cannot_override_steering_envelope_or_endpoint_stop(town_points):
    route = RouteGeometry(town_points, corner_speed_kmh=50.)
    bend = next(i for i, k in enumerate(route.curvatures) if abs(k) > .02)
    assert route.speeds[bend]*3.6 < 35
    assert CURVE_TARGET_ACCEL_MPS2 < STEERING_ACCEL_LIMIT_MPS2
    assert max(v*v*abs(k) for v, k in zip(route.speeds, route.curvatures)) <= CURVE_TARGET_ACCEL_MPS2+1e-8
    # This is the same speed envelope that completed the real capture before
    # the failed forced-50 experiment, including its approach braking.
    assert route.speeds == pytest.approx(RouteGeometry(town_points).speeds)
    assert route.speeds[bend-25] < 60/3.6
    assert route.speeds[50] == pytest.approx(60/3.6)
    assert route.speeds[-1] == 0
    for a, b, s1, s2 in zip(route.speeds, route.speeds[1:], route.s, route.s[1:]):
        assert a*a <= b*b+3*(s2-s1)+1e-8
    trial = TownTrial(town_points, corner_speed_kmh=50.)
    x, y = town_points[0]
    assert trial.update(0, 0, x, y) == ('WARMUP_STOP', 0.)
    end_x, end_y = town_points[-1]
    trial.geometry.index = len(town_points)-2
    assert trial.update(3, 0, end_x, end_y) == ('ROUTE_COMPLETE', 0.)


@pytest.mark.parametrize('value', [-1., 61., float('nan'), float('inf')])
def test_invalid_corner_speed_is_rejected(value):
    with pytest.raises(ValueError):
        RouteGeometry([(0., 0.), (1., 0.), (2., 0.)], corner_speed_kmh=value)


def test_off_route_latches_stop_and_timeout_is_not_success():
    trial = TownTrial([(float(i), 0.0) for i in range(101)])
    assert trial.update(0, 0, 0, 0) == ('WARMUP_STOP', 0.0)
    assert trial.update(3, 5, 1, 2) == ('ROUTE_ABORT', 0.0)
    assert trial.update(4, 0, 1, 0) == ('ROUTE_ABORT', 0.0)
    trial = TownTrial([(float(i), 0.0) for i in range(101)])
    trial.update(0, 0, 0, 0)
    assert trial.update(151, 0, 0, 0) == ('ROUTE_TIMEOUT', 0.0)
    assert not all(evaluate_town_route([])[0].values())


def test_vehicle_steering_scale_uses_kmh_and_rejects_bad_calibration():
    curve = validate_steering_curve([[0., 1.], [60., .8], [120., .7]])
    assert steering_scale(curve, 60/3.6) == pytest.approx(.8)
    assert steering_scale(curve, 30/3.6) == pytest.approx(.9)
    with pytest.raises(ValueError):
        validate_steering_curve([[0., 1.], [60., 0.]])


@pytest.mark.parametrize('steering_lag', [.1, .25])
@pytest.mark.parametrize('corner_speed_kmh,steering_limit_deg', [(0., 0.), (50., 0.), (50., 12.)])
def test_full_town_route_with_synthetic_bicycle(town_points, steering_lag, corner_speed_kmh, steering_limit_deg):
    """Exercise production planning and control with lag and drag over all bends."""
    trial, controller = TownTrial(town_points, corner_speed_kmh=corner_speed_kmh,
                                 fixed_corner_speed=bool(steering_limit_deg)), SpeedPI()
    curve = [[0., 1.], [20., .9], [60., .8], [120., .7]]
    wheelbase, max_angle = 2.8604712, math.radians(70)
    all_poses = []
    for x, y in town_points:
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.w = 1.
        all_poses.append(pose)
    plan, odom = Planning(), Odometry()
    plan.valid = True
    plan.valid_for = Duration(nanosec=250_000_000)
    plan.header.frame_id = plan.target_path.header.frame_id = odom.header.frame_id = 'map'
    odom.child_frame_id = 'base_link'
    x, y = town_points[0]
    yaw = math.atan2(town_points[1][1]-y, town_points[1][0]-x)
    rear_x, rear_y = x-wheelbase*.5*math.cos(yaw), y-wheelbase*.5*math.sin(yaw)
    speed, actual_angle, distance = 0., 0., 0.
    rows, completed = [], None
    for tick in range(3200):
        now = tick*.05+1.
        x, y = rear_x+wheelbase*.5*math.cos(yaw), rear_y+wheelbase*.5*math.sin(yaw)
        phase, target = trial.update(now, speed, x, y)
        pos = trial.position
        sec, nsec = divmod(round(now*1e9), 1_000_000_000)
        plan.header.stamp = odom.header.stamp = Time(sec=sec, nanosec=nsec)
        plan.mode = Planning.FOLLOW if target > 0 else Planning.STOP
        plan.target_speed_mps = target
        plan.target_path.poses = all_poses[max(0, pos.index-3):pos.index+81]
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        odom.twist.twist.linear.x = speed
        throttle, brake, steer, reason = compute_control(plan, odom, now, now, now, now,
            wheelbase=wheelbase, max_steer_angle=max_angle, max_speed=65/3.6,
            speed_controller=controller, town_tracking=True, steering_curve=curve,
            steering_limit_deg=steering_limit_deg)
        assert not (throttle > 0 and brake > 0)
        rows.append(dict(sim_time=now, phase=phase, speed_mps=speed, distance_m=distance,
            carla_x_m=x, carla_y_m=-y, target_kmh=target*3.6,
            cross_track_m=pos.cross_track, route_progress_m=pos.progress,
            route_remaining_m=pos.remaining, route_curvature_1pm=pos.curvature,
            collisions=0, reason=reason, throttle=throttle, brake=brake, steer=steer))
        # Model steering lag and longitudinal resistance, not CARLA/PhysX physics.
        desired_angle = -steer*max_angle*steering_scale(curve, speed)
        actual_angle += (desired_angle-actual_angle)*min(1, .05/steering_lag)
        speed = max(0., speed+(4*throttle-.07*speed-8*brake)*.05)
        rear_x += speed*math.cos(yaw)*.05
        rear_y += speed*math.sin(yaw)*.05
        yaw += speed/wheelbase*math.tan(actual_angle)*.05
        distance += speed*.05
        if phase in ('ROUTE_COMPLETE', 'ROUTE_ABORT', 'ROUTE_TIMEOUT'):
            if completed is None:
                completed = now
            if now-completed > 2:
                break
    output = FilePath(__file__).resolve().parents[4]/'runs/control_verification'
    output.mkdir(parents=True, exist_ok=True)
    suffix = f'_corner_cap_{corner_speed_kmh:g}' if corner_speed_kmh else ''
    if steering_limit_deg:
        suffix = f'_fixed_corner_{corner_speed_kmh:g}_steering_{steering_limit_deg:g}'
    with (output/f'town_synthetic_lag_{steering_lag}{suffix}.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checks, metrics = evaluate_town_route(rows)
    if steering_limit_deg:
        # The experimental trajectory must complete and track, but the original
        # conservative acceleration grade must still truthfully fail.
        assert not checks['curve_speed_within_limit']
        assert all(v for k, v in checks.items() if k != 'curve_speed_within_limit'), (checks, metrics)
        corners = [r for r in rows if abs(r['route_curvature_1pm']) > .02]
        assert sum(48 <= r['speed_mps']*3.6 <= 52 for r in corners)*.05 >= 1.
        assert max(abs(r['steer'])*max_angle*steering_scale(curve, r['speed_mps']) for r in rows) <= math.radians(steering_limit_deg)+1e-8
    else:
        assert all(checks.values()), (checks, metrics)
    assert metrics['peak_speed_kmh'] >= 58
    # Missing data, a collision, or a false success label must not yield PASS.
    bad = deepcopy(rows)
    bad[-1]['collisions'] = 1
    assert not evaluate_town_route(bad)[0]['no_collision']
    assert not evaluate_town_route(rows[::2])[0]['valid_complete_telemetry']
    bad = deepcopy(rows)
    bad[-1]['route_remaining_m'] = 50
    assert not evaluate_town_route(bad)[0]['route_completed']
