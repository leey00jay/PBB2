"""회전 중인 근거리 선행 차량의 뒷면으로 중심 속도를 추정한다."""
import math
from collections import deque

import numpy as np


def turn_velocity(samples, vx, vy):
    if len(samples) < 10 or samples[-1][0] - samples[0][0] < .65 - 1e-7:
        return None
    t, x, y, yaw, length = np.asarray(samples).T
    # 최근 0.5초를 써서 상자 방향의 0.5도 양자화가 기울기에 미치는 영향을 줄인다.
    recent = t >= t[-1] - .5000001
    if recent.sum() < 5:
        return None
    short = t[recent] - t[recent].mean()
    weights = short / (short @ short)
    ego_rate = weights @ np.unwrap(yaw[recent])
    if abs(ego_rate) < .08:
        return None

    # 불규칙한 시각에서도 상수항·일차항과 직교하는 이차항으로 가속도를
    # 구한다. 회전율은 상대 차량 궤적의 (속도 × 가속도) / 속력²이다.
    dt = t - t.mean()
    q = dt**2
    q -= q.mean()
    q -= dt * (q @ dt) / (dt @ dt)
    xy = np.column_stack((x, y))
    mean = dt @ xy / (dt @ dt)
    speed2 = mean @ mean
    if speed2 < 2.5**2:
        return None
    accel = 2 * (q @ xy) / (q @ q)
    rate = (mean[0]*accel[1] - mean[1]*accel[0]) / speed2
    # 상대도 같은 방향으로 돌고 궤적의 RMS 잔차가 한 격자 이내일 때만 쓴다.
    if rate*ego_rate <= 0 or abs(rate-ego_rate) > .15 or abs(rate) < .05:
        return None
    residual = xy - xy.mean(axis=0) - dt[:, None]*mean - .5*q[:, None]*accel
    if np.mean(np.sum(residual**2, axis=1)) > .2**2:
        return None

    # 최근 기울기의 기준 시각에서 마지막 관측까지 회전시켜 자차 축으로
    # 옮긴 뒤, 뒷면에서 중심까지의 회전 속도 차를 진행 방향 법선에 더한다.
    dx, dy = weights @ xy[recent]
    speed = math.hypot(dx, dy)
    if speed < 2.5:
        return None
    # 관측 누락으로 시각이 비대칭이면 기울기 기준은 단순 평균과 다르다.
    # 마지막 시각 기준 위치의 이차항 ½at²이 기울기에 보태는 양을 이용한다.
    lag = -.5 * (weights @ ((t[recent] - t[-1])**2))
    angle = rate*lag - yaw[-1]
    c, s = math.cos(angle), math.sin(angle)
    u, v = dx*c - dy*s, dx*s + dy*c
    scale = .5 * max(length) * rate / speed
    u, v = u - v*scale, v + u*scale
    if u < 2.5 or math.hypot(u, v) > 15. or math.hypot(u-vx, v-vy) > 3.:
        return None
    return [float(u), float(v), 0.]


class TurningVehicles:
    def __init__(self):
        self.history = {}

    def correct(self, objects, stamp, pose):
        self.history = {k: h for k, h in self.history.items()
                        if 0 < stamp-h[-1][0] <= .1500001}
        yaw = pose[3]
        c, s = math.cos(yaw), math.sin(yaw)
        for i, obj in enumerate(objects):
            if obj['classification'] != 'VEHICLE' or obj['confidence'] < .5:
                continue
            x, y, _ = obj['center']
            length, width, _ = obj['size_m']
            # 20m에서 방위각 한 칸은 약 0.20m다. 먼 차량과 옆면은 제외한다.
            if not (x > 2.5 and math.hypot(x, y) <= 20
                    and 2.25 <= length <= 6 and 1.2 <= width <= 2.5):
                continue
            angle = math.remainder(obj['yaw'], math.pi)
            if abs(angle) > math.pi/4:
                continue
            # 가려진 먼 쪽 끝이 바뀌어도 가까운 면의 중앙을 지도 좌표로 추적한다.
            rx = pose[0] + c*x - s*y - .5*length*math.cos(yaw+angle)
            ry = pose[1] + s*x + c*y - .5*length*math.sin(yaw+angle)
            track = self.history.setdefault(obj['track_id'], deque(maxlen=21))
            track.append((stamp, rx, ry, yaw, length))
            while stamp-track[0][0] > 1.0000001:
                track.popleft()
            vx, vy, _ = obj['velocity_mps']
            if obj['velocity_valid'] and vx > 2.5:
                velocity = turn_velocity(track, vx, vy)
                if velocity is not None:
                    # 추적기가 보관한 원본은 다음 관측 연결과 외삽에 그대로 쓴다.
                    objects[i] = dict(obj, velocity_mps=velocity)
