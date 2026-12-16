"""Small, testable control rules. No CARLA or ROS network dependency."""

import math
from .lateral import steering_scale, STEERING_ACCEL_LIMIT_MPS2, validate_steering_curve
from .timing import TIME_EPS_NS, TIME_EPS_S


# 2단에서 내려오는 동안 약한 제동도 바퀴를 잠근다. 기어 대신 속도를 사용한다.
SHIFT_SPEED_MPS = 16./3.6
SHIFT_THROTTLE = .15
APPROACH_DECEL_MPS2 = 1.1
LATE_STOP_DECEL_MPS2 = 2.5
FINAL_BRAKE_MPS = 3./3.6
FINAL_BRAKE_DISTANCE_M = .15
APPROACH_DELAY_S = .2
HOLD_DISTANCE_M = .5
HAZARD_HOLD_NS = 1_000_000_000


def seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def freshness(header, valid_for, now_sim, received_wall, now_wall, timeout=0.5):
    if received_wall is None:
        return 'missing'
    if not 0 <= now_wall - received_wall < timeout:
        return 'wall_timeout'
    age = round(now_sim - seconds(header.stamp), 9)
    ttl = round(seconds(valid_for), 9)
    if not 0.0 < ttl <= 1.0:
        return 'invalid_lifetime'
    if not math.isfinite(age) or age < -0.1 - TIME_EPS_S:
        return 'future_stamp'
    if age >= ttl - TIME_EPS_S:
        return 'expired'
    return ''


def quaternion_yaw(q):
    values = (q.x, q.y, q.z, q.w)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite_orientation')
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm < 1e-6:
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
                    wheelbase=2.86047, max_steer_angle=1.22173034, max_speed=9.0,
                    speed_controller=None, steering_curve=None,
                    stop_line_margin=3.2, stop_point_margin=0.8, details=None,
                    slip=None, imu=None, imu_received=None):
    """throttle, brake, CARLA steer, reason 순으로 반환한다."""
    if details is None:
        details = {}
    details.update(target_speed_mps=0., slip_state='NORMAL',
                   slip_compensation=bool(slip and slip.enabled))

    def stop(reason):
        if reason in ('at_stop_target', 'planning_stop', 'minimal_risk_stop', 'zero_target_speed'):
            velocity = odom.twist.twist.linear
            if math.hypot(velocity.x, velocity.y) >= SHIFT_SPEED_MPS:
                details['brake_lock_risk'] = True
        if slip is not None:
            slip.reset()
        if speed_controller is not None:
            speed_controller.reset()
        return 0.0, 1.0, 0.0, reason

    if not all(math.isfinite(v) for v in (now_sim, now_wall)):
        return stop('invalid_time')
    if odom is None or odom_received is None or not 0 <= now_wall - odom_received < .5:
        return stop('odometry_missing_or_stale')
    odom_age = round(now_sim - seconds(odom.header.stamp), 9)
    if not -0.1 - TIME_EPS_S <= odom_age < 0.3 - TIME_EPS_S:
        return stop('odometry_expired')
    if plan is None:
        return stop('planning_missing')
    error = freshness(plan.header, plan.valid_for, now_sim, plan_received, now_wall)
    if error:
        return stop('planning_' + error)
    if not plan.valid:
        return stop('planning_invalid')
    if plan.emergency_stop or plan.mode == plan.EMERGENCY_BRAKE:
        return stop('planning_emergency_stop')
    # 정지 모드라도 유효한 목표점과 양의 접근 속도가 있으면 거기까지 추종한다.
    stopping = plan.mode in (plan.STOP, plan.MINIMAL_RISK_STOP)
    if not stopping and plan.mode not in (plan.FOLLOW, plan.CAUTIOUS, plan.YIELD, plan.AVOID):
        return stop('planning_mode')
    target_speed = float(plan.target_speed_mps)
    if not 0 < max_speed <= 14 or not 0 <= target_speed <= max_speed:
        return stop('target_speed_out_of_range')
    if stopping and (not plan.stop_target_valid or target_speed <= .01):
        return stop('planning_stop' if plan.mode == plan.STOP else 'minimal_risk_stop')
    if not (plan.header.frame_id == odom.header.frame_id == 'map'):
        return stop('planning_frame')
    if odom.child_frame_id != 'base_link':
        return stop('odometry_velocity_frame')
    if plan.target_path.header.frame_id != 'map':
        return stop('path_frame')
    if target_speed <= 0.01:
        return stop('zero_target_speed')
    position = odom.pose.pose.position
    velocity = odom.twist.twist.linear
    values = (position.x, position.y, velocity.x, velocity.y,
              wheelbase, max_steer_angle, stop_line_margin, stop_point_margin)
    if (not all(math.isfinite(v) for v in values) or not 1 < wheelbase < 5
            or not .1 < max_steer_angle < 1.6 or min(stop_line_margin, stop_point_margin) <= 0):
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
    lookahead = min(12.0, 3.0+speed*.5)
    # Pure Pursuit is defined at the rear axle. The commissioning model
    # approximates actor origin as the wheelbase midpoint.
    offset = wheelbase*.5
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
    angle_limit = math.atan2(STEERING_ACCEL_LIMIT_MPS2*wheelbase, speed*speed)
    try:
        scale = steering_scale(validate_steering_curve(steering_curve), speed) if steering_curve is not None else 1.0
    except (ValueError, TypeError, IndexError):
        return stop('invalid_steering_curve')
    if plan.stop_target_valid:
        stop_point = plan.stop_target
        if not all(math.isfinite(v) for v in (stop_point.x, stop_point.y)):
            return stop('invalid_stop_target')
        remaining = ((stop_point.x-position.x)*math.cos(yaw)
                     + (stop_point.y-position.y)*math.sin(yaw))
        margin = stop_line_margin if plan.mode == plan.STOP else stop_point_margin
        remaining -= margin
        details['stop_remaining_m'] = remaining
        # 3 km/h에서 1.1 m/s²로 감속하면 약 .32 m, 4틱 지연을 합쳐 약 .49 m다.
        # 일찍 멈춘 경우 이 안에서는 새 가속을 내지 않는다.
        if (remaining <= 0 or (remaining <= HOLD_DISTANCE_M and speed <= .2)
                or (remaining <= FINAL_BRAKE_DISTANCE_M + 1e-9 and speed <= FINAL_BRAKE_MPS)):
            return stop('at_stop_target')
        approach_speed = math.sqrt(2.*APPROACH_DECEL_MPS2*remaining)
        target_speed = min(target_speed, approach_speed)
    max_angle = max_steer_angle*scale
    limit = min(.4*max_angle, angle_limit) if speed > 5 else .4*max_angle
    angle = max(-limit, min(limit, angle))
    active = False
    if slip is not None:
        yaw_rate = None
        if (imu is not None and imu_received is not None and imu.header.frame_id == 'base_link'
                and 0 <= now_wall-imu_received < .3
                and -.05 - TIME_EPS_S <= round(now_sim-seconds(imu.header.stamp), 9) < .15 - TIME_EPS_S
                and abs(seconds(odom.header.stamp)-seconds(imu.header.stamp)) <= .1 + TIME_EPS_S
                and math.isfinite(imu.angular_velocity.z)):
            yaw_rate = imu.angular_velocity.z
        # 보정 전 Pure Pursuit 곡률을 써서 보정 자체가 다음 오차를 키우지 않게 한다.
        details.update(base_angle_rad=angle, yaw_rad=yaw, odom_stamp=seconds(odom.header.stamp),
                       imu_stamp=seconds(imu.header.stamp) if imu is not None else None)
        reference = speed*math.tan(angle)/wheelbase
        beta = math.atan2(velocity.y, abs(velocity.x))
        # 뒤축 속도 = 원점 속도 + 회전 속도 × 뒤축까지의 위치 벡터.
        rear_vy = velocity.y-offset*yaw_rate if yaw_rate is not None else None
        rear_beta = math.atan2(rear_vy, abs(velocity.x)) if rear_vy is not None else None
        angle, target_speed, active = slip.update(
            now_sim, speed, beta, yaw_rate, reference, angle, target_speed, details, limit,
            rear_beta=rear_beta, rear_vy=rear_vy, wheelbase=wheelbase,
            sample_times=(details['odom_stamp'], details['imu_stamp']))
    # ROS 조향각은 왼쪽 +, CARLA 정규화 조향은 오른쪽 +.
    steer = -angle/max_angle
    details.update(target_speed_mps=target_speed, lookahead_m=lookahead, wheel_angle_rad=angle)
    high_speed = speed >= SHIFT_SPEED_MPS
    # 접근 거리가 부족한 경우에는 바퀴 잠김보다 정지가 우선이다.
    if plan.stop_target_valid:
        required = speed*speed/(2*remaining)
        details['required_decel_mps2'] = required
        if required >= 2.:
            if speed_controller is not None:
                speed_controller.reset()
            if required <= LATE_STOP_DECEL_MPS2:
                return 0., 0., steer, 'tracking_slowdown'
            details['brake_lock_risk'] = speed > FINAL_BRAKE_MPS
            return 0., min(1., required/6.), steer, 'stop_braking'
    if active and slip.state == 'SLIP':
        if (speed_controller is not None and slip.coast and slip.decel_mps2 > 0
                and not plan.stop_target_valid and plan.mode in (plan.FOLLOW, plan.CAUTIOUS)
                and plan.target_speed_mps >= 3.5):
            gas = speed_controller.slip_step(speed, now_sim, slip.decel_mps2, slip.neutral_throttle)
            if gas is not None:
                details.update(slip_reference_mps=speed_controller.slip_reference,
                               target_speed_mps=min(plan.target_speed_mps, speed_controller.slip_reference))
                return gas, 0., steer, 'slip_comp'
        if speed_controller is not None:
            speed_controller.reset()
        braking = not high_speed and not plan.stop_target_valid and not slip.coast
        brake = slip.brake if braking and speed > target_speed + .2 else 0.
        return 0., brake, steer, 'slip_comp'
    allow_brake = not high_speed and not plan.stop_target_valid
    error = target_speed-speed
    # 4틱 지연 동안 줄어들 목표 속도를 미리 뺀다. 3 m/s 이하에서는 유지 페달을 없앤다.
    cap = 1.
    if plan.stop_target_valid:
        predicted = approach_speed - APPROACH_DELAY_S*APPROACH_DECEL_MPS2
        cap = max(0., .35*(predicted-speed) + .15*max(0., speed-3.))
    # 2→1 변속 중 두 페달을 모두 놓아도 급감속한다. 빙판 보정과 급정지는 제외한다.
    floor = SHIFT_THROTTLE if not active and high_speed and target_speed >= 3.5 and error < 0 else 0.
    if speed_controller is not None:
        throttle, brake = speed_controller.step(
            target_speed, speed, now_sim, allow_brake=allow_brake, shift_floor=floor, throttle_cap=cap)
    elif error >= 0:
        throttle, brake = min(.35, cap, .45*error), 0.
    else:
        throttle, brake = floor, min(.6, -.5*error) if allow_brake else 0.
    slowing = brake > 0 or (not allow_brake and throttle <= SHIFT_THROTTLE and error < 0)
    reason = 'tracking_slowdown' if slowing else 'tracking'
    return throttle, brake, steer, 'slip_recover' if active else reason


def _control_fault(reason):
    return reason not in ('tracking', 'tracking_slowdown', 'slip_comp', 'slip_recover',
                          'planning_stop', 'stop_braking',
                          'minimal_risk_stop', 'at_stop_target', 'zero_target_speed',
                          'planning_emergency_stop')


def command_turn_signal(plan, reason):
    """제어 자체 정지 시 깜빡이를 끈다. 비상등과의 우선순위는 브리지가 정한다."""
    if plan is None or _control_fault(reason):
        return 0
    return plan.turn_signal


def command_flags(plan, reason):
    """계획의 경적·비상등을 보존하고, 제어 오류일 때는 비상등을 강제한다."""
    requested = reason == 'planning_emergency_stop'
    fault = _control_fault(reason)
    hazard = fault or bool(plan and plan.hazard_lights)
    horn = bool(plan and plan.horn and not fault)
    return requested or fault, hazard, horn


class HazardHold:
    """비상등 요청이 처음 꺼진 시뮬레이션 시각부터 소등을 늦춘다."""

    def __init__(self):
        self.previous_ns = None
        self.was_requested = False
        self.off_at_ns = None

    def apply(self, command, now_ns):
        if self.previous_ns is not None and now_ns < self.previous_ns:
            # 시뮬레이션을 다시 시작하면 이전 주행의 요청을 버린다.
            self.was_requested = False
            self.off_at_ns = None
        self.previous_ns = now_ns
        requested = command.hazard_lights
        if requested:
            self.off_at_ns = None
        elif self.was_requested:
            self.off_at_ns = now_ns + HAZARD_HOLD_NS
        self.was_requested = requested
        command.hazard_lights = requested or (
            self.off_at_ns is not None and now_ns < self.off_at_ns - TIME_EPS_NS)
