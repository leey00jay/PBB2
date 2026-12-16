"""회전 속도와 옆미끄럼으로 상태를 정한다. 모든 각도는 왼쪽이 양수다."""
from collections import deque
import math

from .timing import TIME_EPS_S


def _sustained(start, value, threshold, now):
    """같은 신호가 같은 방향으로 문턱을 넘긴 첫 시각과 부호."""
    if value is None or abs(value) < threshold:
        return None
    if start is None or start[1] != (value > 0):
        return now, value > 0
    return start


class SlipControl:
    def __init__(self, enabled=True, *, yaw_enter=.06, yaw_exit=.035,
                 beta_enter=.11, beta_exit=.085, enter_s=.15, exit_s=.35,
                 recover_s=.8, gain_s=.3, rate_rad_s=.45, brake=.06, speed_ratio=.7,
                 rear_enter=.03, rear_s=.05, coast=True, decel_mps2=.5,
                 neutral_throttle=.44, rear_speed_enter=.18):
        if not (0 < yaw_exit < yaw_enter and 0 < beta_exit < beta_enter
                and min(enter_s, exit_s, recover_s, rate_rad_s) > 0
                and 0 <= gain_s <= 1 and 0 <= brake <= .15 and 0 < speed_ratio < 1
                and 0 < rear_enter < math.pi/2 and 0 < rear_s <= 1 and isinstance(coast, bool)
                and 0 <= decel_mps2 <= 1 and 0 < neutral_throttle <= .6
                and 0 < rear_speed_enter <= 1):
            raise ValueError('invalid slip settings')
        self.enabled = enabled
        self.yaw_enter, self.yaw_exit = yaw_enter, yaw_exit
        self.beta_enter, self.beta_exit = beta_enter, beta_exit
        self.enter_s, self.exit_s, self.recover_s = enter_s, exit_s, recover_s
        self.gain_s, self.rate_rad_s = gain_s, rate_rad_s
        self.brake, self.speed_ratio = brake, speed_ratio
        self.rear_enter, self.rear_s, self.coast = rear_enter, rear_s, coast
        self.decel_mps2, self.neutral_throttle = decel_mps2, neutral_throttle
        self.rear_speed_enter = rear_speed_enter
        self.reset()

    def reset(self):
        self.state = 'NORMAL'
        self.previous_time = self.previous_angle = None
        self.yaw_since = self.beta_since = self.previous_error = None
        self.low_since = self.recovery_start = None
        self.commands = deque(maxlen=6)
        self.rear_since = self.rear_direction = None

    def _steering(self, angle, beta, yaw_rate, error, dt):
        """SLIP 중 조향 보정량, 그중 옆밀림 보정량, 조향 속도 한도."""
        rate = self.rate_rad_s
        counter = 0.
        correction = max(-.08, min(.08, -self.gain_s*error))
        # 옆밀림이 작은데 기본 조향 쪽으로 더 감으면 복원 직후 다시
        # 과하게 돈다. 이 방향의 추가분은 한 틱의 조향 변화량만 허용한다.
        if correction*angle > 0 and abs(beta) < self.rear_enter:
            step = self.rate_rad_s*dt
            correction = max(-step, min(step, correction))
        # 실제로 더 돌고 차체가 바깥으로 밀릴 때만 옆미끄럼 방향으로
        # 앞바퀴를 더 돌린다. 요 오차가 줄면 추가 조향도 걷어낸다.
        if yaw_rate*error > 0 and yaw_rate*beta < 0:
            weight = min(1., max(0., abs(error)/self.yaw_enter - 1.))
            counter = max(-.08, min(.08, .3*weight*beta))
            correction += counter
            # 큰 과회전에서만 반대 조향을 앞당긴다. 최종 바퀴각 한도는 유지한다.
            if abs(error) > .2:
                rate *= 1.5
        return correction, counter, rate

    def update(self, now, speed, beta, yaw_rate, reference, angle, target, details, limit,
               rear_beta=None, sample_times=None, rear_vy=None, wheelbase=2.86047):
        dt = now - self.previous_time if self.previous_time is not None else .05
        if dt < 0 or dt > .15 + TIME_EPS_S:
            self.reset()
            dt = .05
        # 지연된 IMU는 표본 전에 보낸 마지막 바퀴각 명령도 비교한다. 각도 센서는 없다.
        if self.previous_time is not None and dt > 0:
            self.commands.append((self.previous_time, self.previous_angle))
        detection_ref = reference
        if yaw_rate is not None and sample_times is not None and sample_times[1] < now - TIME_EPS_S:
            for stamp, sent in reversed(self.commands):
                if stamp < sample_times[1] - TIME_EPS_S:
                    detection_ref = speed*math.tan(sent)/wheelbase
                    break
        self.previous_time = now
        error = None if yaw_rate is None else yaw_rate - reference
        fast = speed >= 2.5
        # 지연 중 조향 변화로 설명되는 구간 밖의 오차만 센다. 보정에는 기존 목표를 쓴다.
        yaw_delta = None
        if yaw_rate is not None:
            lower, upper = sorted((reference, detection_ref))
            yaw_delta = yaw_rate - max(lower, min(upper, yaw_rate))
        # 조향을 풀 때 뒤축이 안정적이고 IMU가 직전 명령과 맞으면 한 틱의
        # 조향 응답 지연을 과회전으로 누적하지 않는다.
        unwinding = (self.previous_angle is not None and abs(angle) < abs(self.previous_angle)
                     and rear_beta is not None and abs(rear_beta) < .02
                     and yaw_rate is not None
                     and abs(yaw_rate-speed*math.tan(self.previous_angle)/wheelbase) <= self.yaw_exit)
        self.yaw_since = _sustained(self.yaw_since, yaw_delta if fast and not unwinding else None,
                                    self.yaw_enter, now)
        # 저속 급선회 때 회전만으로 차체 중앙의 옆속도가 커질 수 있다.
        # 뒤축이 경로를 따라가고 회전이 조향과 맞으면 이 신호만으로 진입하지 않는다.
        rolling = (rear_beta is not None and abs(rear_beta) < self.rear_enter
                   and yaw_rate is not None and beta*yaw_rate > 0 and abs(error) <= self.yaw_exit)
        self.beta_since = _sustained(self.beta_since, beta if fast and not rolling else None,
                                     self.beta_enter, now)
        signals = (self.yaw_since, self.beta_since)
        persistent = any(start and now-start[0] >= self.enter_s - TIME_EPS_S for start in signals)
        # 선회 중 뒤축이 바깥으로 밀리면 차체 회전 오차가 커지기 전에도 감지한다.
        # 빠른 정상 선회에서도 뒤축 횡속도가 커진다. 횡속도만으로 감지할 때는
        # 차속의 2% 이상인지도 확인한다(뒤축 각도 약 0.02 rad).
        fast_rear = (rear_vy is not None and abs(rear_vy) >= max(self.rear_speed_enter, .02*speed)
                     and abs(beta) <= .015)
        outward = (speed >= 3.5 and rear_beta is not None and (abs(rear_beta) >= self.rear_enter or fast_rear)
                   and sample_times is not None
                   and abs(sample_times[0]-sample_times[1]) <= .05 + TIME_EPS_S
                   and abs(reference) >= .07 and yaw_rate is not None
                   and yaw_rate*reference > 0 and rear_beta*yaw_rate < 0)
        # 차체가 이미 선회 안쪽으로 움직일 때 감속만으로 뒤축 각도가 커질 수 있다.
        if outward and beta*yaw_rate > 0 and abs(beta) > .015 and rear_vy is not None:
            outward = abs(rear_vy) >= self.rear_speed_enter
        rear_slip = False
        if outward:
            # 같은 센서 표본을 두 번 읽어도 지속 시간으로 세지 않는다.
            times = (now, *sample_times)
            if self.rear_since is None or self.rear_direction != (yaw_rate > 0):
                self.rear_since = times
                self.rear_direction = yaw_rate > 0
            rear_slip = all(t > start and t-start >= self.rear_s - TIME_EPS_S
                            for t, start in zip(times, self.rear_since))
        else:
            self.rear_since = None
        # 교대로 튀는 오차가 회복을 막지 않게 한다. 한 방향 잔차에는 기존 문턱을 유지한다.
        residual = yaw_delta
        if residual is not None and self.previous_error is not None and residual*self.previous_error < 0:
            residual = .5*(residual+self.previous_error)
        self.previous_error = yaw_delta
        low = not fast or (not outward and abs(beta) <= self.beta_exit and
                           (residual is None or abs(residual) <= self.yaw_exit))
        if not low:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = now

        if rear_slip or persistent:
            self.state = 'SLIP'
        elif self.state == 'SLIP' and low and now - self.low_since >= self.exit_s - TIME_EPS_S:
            self.state = 'RECOVER'
            self.recovery_start = now
        elif (self.state == 'RECOVER' and not (any(signals) or outward)
              and now - self.recovery_start >= self.recover_s - TIME_EPS_S):
            self.state = 'NORMAL'

        active = self.enabled and self.state != 'NORMAL'
        correction = 0.
        counter = 0.
        rate = self.rate_rad_s
        if active:
            if self.state == 'SLIP':
                target = min(target, speed*self.speed_ratio)
                if error is not None:
                    correction, counter, rate = self._steering(angle, beta, yaw_rate, error, dt)
            else:
                target = min(target, speed + (now-self.recovery_start)*.8)
            angle += correction
            if self.previous_angle is not None:
                change = rate*dt
                angle = max(self.previous_angle-change, min(self.previous_angle+change, angle))
        angle = max(-limit, min(limit, angle))
        self.previous_angle = angle
        details.update(slip_state=self.state, slip_compensation=self.enabled,
                       rear_beta_rad=rear_beta, rear_vy_mps=rear_vy, rear_slip=rear_slip,
                       yaw_rate_rad_s=yaw_rate, yaw_ref_rad_s=reference,
                       detection_ref_rad_s=detection_ref, detection_error_rad_s=yaw_delta,
                       yaw_error_rad_s=error, beta_rad=beta, correction_rad=correction,
                       counter_steer_rad=counter, steer_rate_limit_rad_s=rate)
        return angle, target, active
