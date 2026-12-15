"""Decision-to-control commissioning with synthetic dynamics, not CARLA physics."""
import csv
import math
from pathlib import Path

from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from pp_interfaces.msg import Planning

from pp_control.core import compute_control
from pp_control.lateral import steering_scale
from pp_control.longitudinal import SpeedPI
from pp_control.planning_trial import PlanningTrial, evaluate_planning_trial
from pp_control.town_route import TownTrial
from test_town_route import town_points


def test_sequence_times_out_and_does_not_call_failure_success():
    trial = PlanningTrial()
    trial.update(0, 0, 'WARMUP_STOP', 0, 0)
    assert trial.update(2, 0, 'ROUTE_DRIVE', 60/3.6, 0).phase == 'COMMAND_CRUISE_60'
    failed = trial.update(50, 0, 'ROUTE_DRIVE', 60/3.6, 0)
    assert failed.phase == 'COMMAND_ABORT' and failed.mode == 'STOP' and failed.speed == 0
    assert trial.update(51, 60/3.6, 'ROUTE_DRIVE', 60/3.6, 0).phase == 'COMMAND_ABORT'
    assert not all(evaluate_planning_trial([], [])[0].values())


def test_full_decision_sequence_on_town_geometry(town_points):
    route, trial, pi = TownTrial(town_points), PlanningTrial(), SpeedPI()
    curve = [[0., 1.], [20., .9], [60., .8], [120., .7]]
    wheelbase, max_angle = 2.86047, math.radians(70)
    poses = []
    for x, y in town_points:
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.w = 1.
        poses.append(p)
    x, y = town_points[0]
    yaw = math.atan2(town_points[1][1]-y, town_points[1][0]-x)
    rear_x, rear_y = x-wheelbase*.5*math.cos(yaw), y-wheelbase*.5*math.sin(yaw)
    speed = actual_angle = 0.
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = 'map', 'base_link'
    plan, received = None, None
    rows, plans, finished = [], [], None
    for tick in range(3000):
        now = 1+tick*.05
        x, y = rear_x+wheelbase*.5*math.cos(yaw), rear_y+wheelbase*.5*math.sin(yaw)
        phase, cap = route.update(now, speed, x, y)
        pos = route.position
        decision = trial.update(now, speed, phase, cap, pos.curvature)
        sec, nsec = divmod(round(now*1e9), 1_000_000_000)
        odom.header.stamp = Time(sec=sec, nanosec=nsec)
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        odom.twist.twist.linear.x = speed
        if decision.publish:
            plan = Planning()
            plan.header.stamp, plan.header.frame_id = odom.header.stamp, 'map'
            plan.plan_id, plan.valid = tick+1, True
            plan.valid_for = Duration(nanosec=250_000_000)
            plan.mode = getattr(Planning, decision.mode)
            plan.emergency_stop = decision.mode == 'EMERGENCY_BRAKE'
            plan.target_speed_mps = decision.speed
            plan.target_path.header = plan.header
            if decision.mode not in ('STOP', 'EMERGENCY_BRAKE'):
                plan.target_path.poses = poses[max(0, pos.index-3):pos.index+81]
            received = now
            plans.append(dict(plan_id=plan.plan_id, stamp=now, mode=plan.mode))
        throttle, brake, steer, reason = compute_control(plan, odom, now, received, now, now,
            wheelbase=wheelbase, max_steer_angle=max_angle, max_speed=65/3.6,
            speed_controller=pi, town_tracking=True, steering_curve=curve)
        rows.append(dict(sim_time=now, phase=decision.phase, speed_mps=speed,
            throttle=throttle, brake=brake, cross_track_m=pos.cross_track,
            route_curvature_1pm=pos.curvature, route_progress_m=pos.progress,
            collisions=0, source_plan_id=plan.plan_id, reason=reason,
            hazard_lights=int(reason not in ('tracking', 'tracking_slowdown', 'planning_stop', 'zero_target_speed'))))
        actual_angle += (-steer*max_angle*steering_scale(curve, speed)-actual_angle)*.2
        speed = max(0., speed+(4*throttle-.07*speed-8*brake)*.05)
        rear_x += speed*math.cos(yaw)*.05
        rear_y += speed*math.sin(yaw)*.05
        yaw += speed/wheelbase*math.tan(actual_angle)*.05
        if decision.phase in ('PLANNING_DROPOUT', 'COMMAND_ABORT'):
            if finished is None:
                finished = now
            if now-finished >= 6:
                break
    output = Path(__file__).resolve().parents[4]/'runs/control_verification'
    output.mkdir(parents=True, exist_ok=True)
    with (output/'planning_synthetic.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checks, metrics = evaluate_planning_trial(rows, plans)
    assert all(checks.values()), (checks, metrics, rows[-1])
    assert not evaluate_planning_trial(rows, [p for p in plans if p['mode'] != 5])[0]['emergency_brake_within_300ms']
    broken = [dict(r) for r in rows]
    for r in broken:
        r['source_plan_id'] = 0
    assert not evaluate_planning_trial(broken, plans)[0]['emergency_brake_within_300ms']
    broken = [dict(r) for r in rows]
    broken[-1]['collisions'] = 1
    assert not evaluate_planning_trial(broken, plans)[0]['no_collision']
