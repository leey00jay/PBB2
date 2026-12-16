"""Speed-dependent steering calibration for the Town10HD test."""
import math

# 계획 횡가속 2.0에 추종 보정 여유를 둔다.
STEERING_ACCEL_LIMIT_MPS2 = 2.5


def validate_steering_curve(curve):
    if not curve or any(len(p) != 2 or not all(math.isfinite(v) for v in p)
                        or p[0] < 0 or not .05 <= p[1] <= 1 for p in curve):
        raise ValueError('Invalid vehicle steering curve')
    if any(b[0] <= a[0] for a, b in zip(curve, curve[1:])):
        raise ValueError('Steering speed keys must increase')
    return curve


def steering_scale(curve, speed_mps):
    """CARLA 0.9.16 NW vehicle curve keys use km/h, values scale wheel angle."""
    speed = abs(speed_mps)*3.6
    if speed <= curve[0][0]:
        return curve[0][1]
    for a, b in zip(curve, curve[1:]):
        if speed <= b[0]:
            t = (speed-a[0])/(b[0]-a[0])
            return a[1]*(1-t)+b[1]*t
    return curve[-1][1]
