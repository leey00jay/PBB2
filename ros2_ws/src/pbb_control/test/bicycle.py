"""평면 동적 자전거 모형. 시뮬레이터의 타이어·구동계를 재현하지는 않는다."""
import json
import math
from pathlib import Path

from pbb_control.core import compute_control
from pbb_control.lateral import steering_scale
from pbb_control.longitudinal import SpeedPI
from pbb_control.slip import SlipControl
from samples import Obj, inputs, stamp

CONFIG = json.loads((Path(__file__).resolve().parents[4] / 'config/control.json').read_text())
L = CONFIG['wheelbase_m']
V = 30/3.6
ICE_START, ICE_END = 17., 32.


class Bicycle:
    mass, inertia = 1650., 2800.
    front, rear = 1.28, L-1.28

    def __init__(self):
        self.x = self.y = self.yaw = self.v = self.r = 0.
        self.u = V

    def forces(self, gas, brake, ff, fr, mu, dt):
        a, b, m = self.front, self.rear, self.mass
        # 선형 횡력과 종력의 합력을 축별 마찰원 안으로 제한한다.
        drive = m*(4*gas - 8*brake)
        def tire(fx, fy, load):
            scale = min(1., mu*load/max(.001, math.hypot(fx, fy)))
            return fx*scale, fy*scale

        xf, yf = tire(drive*.6, 85000*ff, m*9.81*b/L)
        xr, yr = tire(drive*.4, 90000*fr, m*9.81*a/L)
        return xf, yf, xr, yr, .03*self.u

    def step(self, gas, brake, angle, mu, dt=.01):
        a, b, m = self.front, self.rear, self.mass
        u, v, r = self.u, self.v, self.r
        ff = angle - math.atan2(v+a*r, u)
        fr = -math.atan2(v-b*r, u)
        xf, yf, xr, yr, drag = self.forces(gas, brake, ff, fr, mu, dt)
        c, s = math.cos(angle), math.sin(angle)
        xf, yf = c*xf - s*yf, s*xf + c*yf
        self.x += (u*math.cos(self.yaw) - v*math.sin(self.yaw))*dt
        self.y += (u*math.sin(self.yaw) + v*math.cos(self.yaw))*dt
        self.yaw += r*dt
        self.u += ((xf+xr)/m + v*r - drag)*dt
        self.v += ((yf+yr)/m - u*r)*dt
        self.r += (a*yf-b*yr)/self.inertia*dt


def road(case, s):
    if callable(case):
        return case(s)
    # 20 m 직선 다음 반경 40 m 원호 30 m 또는 28 m 동안 3.4 m 차선 변경.
    d = s-20.
    if case == 'curve':
        f = min(30., max(0., d))
        yaw = f/40.
        return (20+40*math.sin(yaw)+(d-f)*math.cos(yaw),
                40*(1-math.cos(yaw))+(d-f)*math.sin(yaw), yaw)
    q = min(1., max(0., d/28.))
    return (s, 3.4*q**3*(10-15*q+6*q*q),
            math.atan(3.4*30*q*q*(1-q)**2/28))


def project(case, car, s):
    for _ in range(4):
        x, y, yaw = road(case, s)
        ds = (car.x-x)*math.cos(yaw)+(car.y-y)*math.sin(yaw)
        s += ds*math.cos(yaw) if case == 'change' else ds
    x, y, yaw = road(case, s)
    return s, math.hypot(car.x-x, car.y-y), abs(math.degrees(car.yaw-yaw))


def simulate(case, mu, enabled, *, ice=(ICE_START, ICE_END), seconds=12.):
    pi = SpeedPI()
    slip = SlipControl(enabled, **CONFIG['slip'])
    car, s = Bicycle(), 0.
    rows = []
    car.x, car.y, car.yaw = road(case, 0.)
    for i in range(round(20*seconds)):
        t = i*.05
        s, distance, heading = project(case, car, s)
        path = [road(case, s+j)[:2] for j in range(-2, 41)]
        plan, odom = inputs(t, car.u, car.x, car.y, car.yaw, path, V)
        odom.twist.twist.linear.y = car.v
        imu = Obj(header=Obj(stamp=stamp(t), frame_id='base_link'), angular_velocity=Obj(z=car.r))
        details = {}
        gas, brake, steer, reason = compute_control(
            plan, odom, t, t, t, t, L, CONFIG['max_steer_angle_rad'],
            speed_controller=pi, steering_curve=CONFIG['steering_curve_kmh'],
            slip=slip, imu=imu, imu_received=t, details=details)
        scale = steering_scale(CONFIG['steering_curve_kmh'], math.hypot(car.u, car.v))
        angle = -steer*CONFIG['max_steer_angle_rad']*scale
        rows.append(dict(t=t, s=s, speed=car.u, distance=distance, heading=heading,
                         gas=gas, brake=brake, angle=angle, reason=reason, **details))
        if 'yaw_error_rad_s' not in details:
            break
        for _ in range(5):
            car.step(gas, brake, angle, mu if ice[0] <= s < ice[1] else .9)
    return rows


def metrics(rows):
    exit_t = next(r['t'] for r in rows if r['s'] >= ICE_END)
    # 빙판 이탈 이후 마지막 허용범위 초과에서 돌아온 시각. 끝까지 유지되어야 한다.
    outside = [r['t'] for r in rows if r['t'] >= exit_t and
               (r['distance'] > .35 or abs(r['yaw_error_rad_s']) > .05 or r['heading'] > 3)]
    recovery = max(outside)+.05-exit_t if outside else 0.
    if recovery+exit_t > rows[-1]['t']-.5:
        recovery = math.inf
    return (max(r['distance'] for r in rows), max(abs(r['yaw_error_rad_s']) for r in rows),
            recovery, max(r['heading'] for r in rows), sum(r['slip_state'] == 'SLIP' for r in rows))


if __name__ == '__main__':
    for case in ('curve', 'change'):
        for mu in (.9, .10):
            for enabled in (False, True):
                rows = simulate(case, mu, enabled)
                print(case, mu, enabled, 'max_m=%.4f max_rad_s=%.4f recovery=%.2f max_deg=%.3f slip_ticks=%d'
                      % metrics(rows))
