"""제어 명령 검사 (기존 pp 규칙 유지). 문제가 있으면 이유 문자열, 없으면 ''."""
import math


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


def validate_command(command, now_sim, received_wall, now_wall, speed):
    if command is None:
        return 'command_missing'
    if not command.valid:
        return 'command_invalid'
    error = freshness(command.header, command.valid_for, now_sim, received_wall, now_wall)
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
        return 'reverse_unsupported'
    if command.hand_brake and speed > 0.2:
        return 'moving_hand_brake'
    return ''
