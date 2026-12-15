"""Small, testable control rules. No CARLA or ROS network dependency."""

import math
from .lateral import steering_scale, STEERING_ACCEL_LIMIT_MPS2, validate_steering_limit


def seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def freshness(header, valid_for, now_sim, received_wall, now_wall, timeout=0.5):
    if received_wall is None:
        return 'missing'
    if now_wall - received_wall >= timeout:
        return 'wall_timeout'
    age = now_sim - seconds(header.stamp)
    ttl = seconds(valid_for)
    if not 0.0 < ttl <= 1.0:
        return 'invalid_lifetime'
    if age < -0.1:
        return 'future_stamp'
    if age >= ttl:
        return 'expired'
    return ''


def quaternion_yaw(q):
    values = (q.x, q.y, q.z, q.w)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite_orientation')
    norm = math.sqrt(sum(v * v for v in values))
    if norm < 1e-6:
        raise ValueError('invalid_orientation')
    x, y, z, w = (v / norm for v in values)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def validate_command(command, now_sim, received_wall, now_wall, speed):
    if command is None:
        return 'command_missing'
    if not command.valid:
        return 'command_invalid'
    error = freshness(command.header, command.valid_for, now_sim,
                      received_wall, now_wall)
    if error:
        return 'command_' + error
    if command.header.frame_id != 'base_link':
        return 'command_frame'
    for name, lower, upper in [('throttle', 0, 1), ('brake', 0, 1), ('steer', -1, 1)]:
        value = getattr(command, name)
        if not math.isfinite(value) or not lower <= value <= upper:
            return 'command_' + name
    if command.throttle > 0 and command.brake > 0:
        return 'command_conflicting_pedals'
    if command.reverse:
        return 'reverse_unsupported_in_first_demo'
    if command.hand_brake and speed > 0.2:
        return 'moving_hand_brake'
    return ''


def compute_control(plan, odom, now_sim, plan_received, odom_received, now_wall,
                    wheelbase=2.8, max_steer_angle=0.7, max_speed=3.0,
                    speed_controller=None, town_tracking=False, steering_curve=None,
                    steering_limit_deg=0.0):
    """Return throttle, brake, CARLA-normalized steer, reason.

    This first controller uses proportional speed control and Pure Pursuit.
    Low-friction control and perception are deliberately outside this module.
    """
    def stop(reason):
        if speed_controller is not None:
            speed_controller.reset()
        return 0.0, 1.0, 0.0, reason

    try:
        validate_steering_limit(steering_limit_deg)
    except (ValueError, TypeError):
        return stop('invalid_steering_limit')
    if odom is None or odom_received is None or now_wall - odom_received >= 0.5:
        return stop('odometry_missing_or_stale')
    odom_age = now_sim - seconds(odom.header.stamp)
    if odom_age < -0.1 or odom_age >= 0.3:
        return stop('odometry_expired')
    if plan is None:
        return stop('planning_missing')
    error = freshness(plan.header, plan.valid_for, now_sim, plan_received, now_wall)
    if error:
        return stop('planning_' + error)
    if not plan.valid:
        return stop('planning_invalid')
    if plan.emergency_stop:
        return stop('planning_emergency_stop')
    if plan.mode == plan.EMERGENCY_BRAKE:
        return stop('planning_emergency_stop')
    if plan.mode == plan.MINIMAL_RISK_STOP:
        return stop('minimal_risk_stop')
    if plan.mode == plan.STOP:
        return stop('planning_stop')
    if plan.mode not in (plan.FOLLOW, plan.CAUTIOUS, plan.YIELD, plan.AVOID):
        return stop('planning_mode')
    if not (plan.header.frame_id == odom.header.frame_id == 'map'):
        return stop('planning_frame')
    if odom.child_frame_id != 'base_link':
        return stop('odometry_velocity_frame')
    if plan.target_path.header.frame_id != 'map':
        return stop('path_frame')
    target_speed = float(plan.target_speed_mps)
    if not math.isfinite(target_speed) or not 0 <= target_speed <= max_speed:
        return stop('target_speed_out_of_range')
    if target_speed <= 0.01:
        return stop('zero_target_speed')
    position = odom.pose.pose.position
    velocity = odom.twist.twist.linear
    values = (position.x, position.y, velocity.x, velocity.y,
              wheelbase, max_steer_angle)
    if not all(math.isfinite(v) for v in values) or min(wheelbase, max_steer_angle) <= 0:
        return stop('invalid_vehicle_state')
    try:
        yaw = quaternion_yaw(odom.pose.pose.orientation)
    except ValueError as exc:
        return stop(str(exc))
    speed = math.hypot(velocity.x, velocity.y)
    path = plan.target_path.poses
    if len(path) < 2:
        return stop('path_missing')
    if any(p.header.frame_id != 'map' or not all(math.isfinite(v) for v in
           (p.pose.position.x, p.pose.position.y)) for p in path):
        return stop('path_invalid')
    nearest = min(range(len(path)), key=lambda i: math.hypot(
        path[i].pose.position.x-position.x, path[i].pose.position.y-position.y))
    near = path[nearest].pose.position
    if math.hypot(near.x-position.x, near.y-position.y) > 3.0:
        return stop('path_too_far')
    lookahead = max(3.0, min(12.0, 3.0+speed*.5)) if town_tracking else max(3.0, speed * 1.5)
    # Pure Pursuit is defined at the rear axle. The commissioning model
    # approximates actor origin as the wheelbase midpoint.
    offset = wheelbase*.5 if town_tracking else 0.0
    origin_x = position.x-offset*math.cos(yaw)
    origin_y = position.y-offset*math.sin(yaw)
    target = None
    for pose in path[nearest:]:
        dx, dy = pose.pose.position.x-origin_x, pose.pose.position.y-origin_y
        forward = math.cos(yaw)*dx + math.sin(yaw)*dy
        if forward > 0.2:
            target = (dx, dy)
            if math.hypot(dx, dy) >= lookahead:
                break
    if target is None:
        return stop('path_end')
    dx, dy = target
    local_y = -math.sin(yaw)*dx + math.cos(yaw)*dy
    angle = math.atan2(2.0*wheelbase*local_y, dx*dx+dy*dy)
    if steering_limit_deg:
        # Explicit simulation experiment: bound the requested wheel angle
        # directly instead of the baseline speed-dependent acceleration cap.
        angle_limit = math.radians(steering_limit_deg)
        angle = max(-angle_limit, min(angle_limit, angle))
    elif speed > 5:
        angle_limit = math.atan2(STEERING_ACCEL_LIMIT_MPS2*wheelbase, speed*speed)
        angle = max(-angle_limit, min(angle_limit, angle))
    # ROS y-left -> CARLA positive steering to the right.
    scale = steering_scale(steering_curve, speed) if steering_curve else 1.0
    steer = max(-0.4, min(0.4, -angle / (max_steer_angle*scale)))
    if plan.stop_target_valid:
        stop_point = plan.stop_target
        if not all(math.isfinite(v) for v in (stop_point.x, stop_point.y)):
            return stop('invalid_stop_target')
        remaining = ((stop_point.x-position.x)*math.cos(yaw)
                     + (stop_point.y-position.y)*math.sin(yaw))
        if remaining <= 0.8:
            return stop('at_stop_target')
        target_speed = min(target_speed, math.sqrt(2.0*1.5*(remaining-0.8)))
    error = target_speed-speed
    if speed_controller is not None:
        throttle, brake = speed_controller.step(target_speed, speed, now_sim)
        return throttle, brake, steer, 'tracking' if brake == 0 else 'tracking_slowdown'
    if error >= 0:
        return min(0.35, 0.45*error), 0.0, steer, 'tracking'
    return 0.0, min(0.6, -0.5*error), steer, 'tracking_slowdown'
