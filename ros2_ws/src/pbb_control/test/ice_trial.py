"""실측 감속을 맞춘 민감도 시험. 바퀴 회전수·변속기는 알 수 없어 모형에서 제외."""
from collections import deque
import math
from pathlib import Path

from bicycle import Bicycle, CONFIG, L, V, project
from route_trial import route_section
from samples import inputs, Obj, stamp
from pbb_control.core import compute_control
from pbb_control.lateral import steering_scale
from pbb_control.longitudinal import SpeedPI
from pbb_control.slip import SlipControl

ROAD = route_section(Path(__file__).resolve().parents[4] / 'config/route.json', 0)
# 실측 평균 감속 (m/s²) / g. CARLA 마찰 상자 설정값과 구분한다.
GRIP = {0.18: 1.47/9.81, 0.19: 1.54/9.81, 0.20: 1.64/9.81, 0.25: 2.02/9.81}


class IceCar(Bicycle):
    mass = 1696.

    def __init__(self, coast=1.29, front_share=.5, neutral=.44):
        super().__init__()
        self.coast, self.front_share = coast, front_share
        self.neutral = neutral
        self.drive = 0.

    def forces(self, gas, brake, ff, fr, mu, dt):
        # v2 끔의 유지 페달에는 선회 저항이 포함된다. 앞축 회전으로 모형에서
        # 다시 생기는 저항 약 0.10 m/s²를 페달 단위로 빼고 종력을 계산한다.
        hold = self.neutral - .014 + .01*(math.hypot(self.u, self.v)-V)
        demand = max(-self.coast, 7.26*(gas-hold))
        # 완전히 놓았을 때는 두 틱 안에 감속이 나타났다.
        self.drive += (demand-self.drive)*dt/(.05 if gas == 0 else .18)
        # 0.18에서 직선 제동 1.47, 정속 선회 횡가속 1.43 m/s².
        lateral_ratio = 1.43/1.47 if mu < .3 else 1.

        def axle(slip, load, share):
            limit = mu*load*9.81
            # 종력 우선 포화 시 남은 횡력. 양 축 구동 배분은 가정이다.
            fx = self.mass*(self.drive*share - 14*brake*load/self.mass)
            fx = max(-limit, min(limit, fx))
            available = math.sqrt(max(0., limit**2-fx**2))*lateral_ratio
            return fx, max(-available, min(available, 90000*slip))
        xf, yf = axle(ff, self.mass*self.rear/L, self.front_share)
        xr, yr = axle(fr, self.mass*self.front/L, 1-self.front_share)
        return xf, yf, xr, yr, 0.


def braking(mu):
    car = IceCar()
    initial = car.u = 28.4/3.6
    for i in range(1000):
        car.step(0., 1., 0., mu)
        if car.u < .1:
            return (initial-car.u)/((i+1)*.01), car.x
    raise AssertionError('정지 실패')


def trial(slip, mu, *, coast=1.29, front_share=.5, delay=1, cruise=False, road=ROAD,
          neutral=.44, entry=None, target_speed=V, initial_drive=0., initial_gas=.445,
          kick_s=None, delta_r=0., kick_ticks=1, inertia=None, end_s=266.):
    car = IceCar(coast, front_share, neutral)
    if inertia is not None:
        car.inertia = inertia
    kick_left = 0
    s = 177.
    car.x, car.y, car.yaw = road(s)
    car.u = target_speed if cruise else 20/3.6
    pi = SpeedPI()
    pedal = neutral+.01*(car.u-V)
    angle = 0.
    if entry is not None:
        # 기록에서 시작할 때만 진입 직전의 차량 상태와 제어기 이력을 복원한다.
        s, car.x, car.y, car.yaw, v, beta, car.r = entry
        car.u, car.v = v*math.cos(beta), v*math.sin(beta)
        pedal, angle = initial_gas, .071
        car.drive = initial_drive
        pi.reference = target_speed
        pi.last_output = (pedal, 0.)
    pi.integral = (.446 if entry is not None else pedal)/pi.ki
    pending = deque([(pedal, 0., angle)]*delay)
    rows = []
    for i in range(400):
        t = i*.05
        s, distance, heading = project(road, car, s)
        # 외부 각충격량 I_z·Δr을 지정한 틱에 나눈다. 위치·자세·속도 벡터는 그대로다.
        if kick_s is not None and s >= kick_s:
            kick_left = kick_ticks
            kick_s = None
        if kick_left:
            car.r += delta_r/kick_ticks
            kick_left -= 1
        # 약한 차선/정상 전환을 단순화. 빠르게 진입하는 정속 조건도 별도 시험.
        target = target_speed if cruise or 211 <= s < 215 or 219 <= s < 223 else 20/3.6
        path = [road(s+j)[:2] for j in range(-2, 35)]
        plan, odom = inputs(t, car.u, car.x, car.y, car.yaw, path, target)
        odom.twist.twist.linear.y = car.v
        imu = Obj(header=Obj(stamp=stamp(t), frame_id='base_link'), angular_velocity=Obj(z=car.r))
        details = {}
        gas, brake, steer, reason = compute_control(
            plan, odom, t, t, t, t, L, CONFIG['max_steer_angle_rad'],
            speed_controller=pi, steering_curve=CONFIG['steering_curve_kmh'],
            slip=slip, imu=imu, imu_received=t, details=details)
        speed = math.hypot(car.u, car.v)
        angle = -steer*CONFIG['max_steer_angle_rad']*steering_scale(CONFIG['steering_curve_kmh'], speed)
        pending.append((gas, brake, angle))
        gas, brake, angle = pending.popleft()
        rows.append(dict(t=t, s=s, speed=speed, distance=distance, heading=abs(math.remainder(heading, 360.)),
                         gas=gas, brake=brake, angle=angle, reason=reason, **details))
        if s >= end_s or speed < 1 or 'beta_rad' not in details:
            break
        for _ in range(5):
            car.step(gas, brake, angle, mu if 211.5 <= s < 254.5 else 1.33)
    return rows


if __name__ == '__main__':
    for box, mu in GRIP.items():
        print('box', box, 'mu', round(mu, 4), 'braking', braking(mu))
        for cruise in (False, True):
            for enabled in (False, True):
                rows = trial(SlipControl(enabled, **CONFIG['slip']), mu, cruise=cruise)
                print('cruise', cruise, 'comp', enabled, 'peak_m %.3f deg %.2f slip %d s %.1f' % (
                    max(r['distance'] for r in rows), max(r['heading'] for r in rows),
                    sum(r['slip_state'] == 'SLIP' for r in rows), rows[-1]['s']))
