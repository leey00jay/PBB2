"""PI speed control with setpoint ramping and conditional anti-windup."""
import math

from .timing import TIME_EPS_S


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
        self.shift_until = -math.inf
        self.last_output = (0.0, 0.0)
        self.slip_reference = None

    def slip_step(self, speed, now, decel, neutral):
        """주행 중 페달을 한 번에 놓아 뒷바퀴가 밀리는 것을 줄인다."""
        if self.previous_time is None or not 0 <= now-self.previous_time <= .15 + TIME_EPS_S:
            return None
        previous, brake = self.last_output
        if brake or previous <= 0 or speed < 3.5:
            return None
        dt = now-self.previous_time
        if self.slip_reference is None:
            # 실제로 유지 페달을 쓰고 있던 경우에만 적용한다.
            if self.ki*self.integral < .28 or previous < .25:
                return None
            self.slip_reference = speed
        # 30 km/h 부근에서 먼저 속도를 낮추고 27 km/h 아래에서는 감속을 줄인다.
        decel *= .6 + .4*max(0., min(1., speed-7.5))
        self.slip_reference = max(0., self.slip_reference-decel*dt)
        # 30 km/h 근처에서 측정한 페달 이득으로 감속분을 미리 뺀다.
        hold = neutral + .01*(speed-30/3.6)
        error = self.slip_reference-speed
        effort = hold-decel/7.26 + .2*error
        # 속도가 계획한 경사보다 빨리 줄면 유지 페달까지만 복원한다.
        gas = max(0., min(self.max_throttle, previous+.25*dt, hold, effort))
        self.last_output = (gas, 0.)
        self.previous_time = now
        # RECOVER 첫 틱에서 기존 PI가 0부터 다시 가속하지 않게 한다.
        self.reference = speed
        self.integral = gas/self.ki
        return gas

    def step(self, target, speed, now, *, allow_brake=True, shift_floor=0., throttle_cap=1.):
        self.slip_reference = None
        if not all(math.isfinite(v) for v in (target, speed, now)) or target < 0 or speed < 0:
            self.reset()
            return 0.0, 1.0
        dt = now-self.previous_time if self.previous_time is not None else .05
        if dt == 0:
            return self.last_output if allow_brake else (min(self.last_output[0], throttle_cap), 0.)
        if dt < 0 or dt > .3 + TIME_EPS_S:
            self.reset()
            dt = .05
        if self.reference is None:
            self.reference = speed
        change = target-self.reference
        # 감속 요청이 끝나면 하한도 해제한다. 정속 중 과속에 계속 가속하지 않는다.
        if change < 0:
            self.shift_until = now + 1.
        elif change > 0:
            self.shift_until = -math.inf
        self.reference += max(-3.5*dt, min(self.accel_limit*dt, change))
        error = self.reference-speed
        candidate = max(-5.0, min(8.0, self.integral + error*dt))
        effort = self.kp*error+self.ki*candidate
        # 실제 페달 한도 밖으로 더 밀어내는 오차는 적분하지 않는다.
        floor = min(self.max_throttle, shift_floor) if now < self.shift_until - TIME_EPS_S else 0.
        lower = -.7 if allow_brake else floor
        upper = min(self.max_throttle, max(floor, throttle_cap))
        if (lower <= effort <= upper
                or effort > upper and error < 0
                or effort < lower and error > 0):
            self.integral = candidate
        effort = max(lower, min(upper, effort))
        self.previous_time = now
        self.last_output = (max(0., effort), max(0., -effort))
        return self.last_output
