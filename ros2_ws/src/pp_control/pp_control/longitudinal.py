"""PI speed control with setpoint ramping and conditional anti-windup."""
import math


class SpeedPI:
    def __init__(self, max_throttle=.8, kp=.35, ki=.12, accel_limit=2.0):
        if not 0 < max_throttle <= 1 or min(kp, ki, accel_limit) <= 0:
            raise ValueError('Invalid speed controller parameters')
        self.max_throttle, self.kp, self.ki = max_throttle, kp, ki
        self.accel_limit = accel_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.reference = None
        self.previous_time = None
        self.last_output = (0.0, 0.0)

    def step(self, target, speed, now):
        if not all(math.isfinite(v) for v in (target, speed, now)) or target < 0 or speed < 0:
            self.reset()
            return 0.0, 1.0
        dt = now-self.previous_time if self.previous_time is not None else .05
        if dt == 0:
            return self.last_output
        if dt < 0 or dt > .3:
            self.reset()
            dt = .05
        if self.reference is None:
            self.reference = speed
        change = target-self.reference
        self.reference += max(-3.5*dt, min(self.accel_limit*dt, change))
        error = self.reference-speed
        candidate = max(-5.0, min(8.0, self.integral + error*dt))
        effort = self.kp*error+self.ki*candidate
        if (-.7 <= effort <= self.max_throttle
                or effort > self.max_throttle and error < 0
                or effort < -.7 and error > 0):
            self.integral = candidate
        effort = self.kp*error+self.ki*self.integral
        self.previous_time = now
        if effort >= 0:
            result = min(self.max_throttle, effort), 0.0
        else:
            result = 0.0, min(.7, -effort)
        self.last_output = result
        return result
