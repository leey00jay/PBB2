"""회전 중 가까운 앞차의 뒷면 궤적으로 순간적인 상자 방향 오류를 보정한다."""
import math

import numpy as np


def _estimate(history, obj, pose):
    t, x, y, heading, length, width, ego, moving = np.asarray(history).T
    t = t - t[-1]
    if abs(math.remainder(ego[-1]-ego[0], math.tau)) < .08*(-t[0]):
        return obj

    # 관측한 뒤판과 옆면 조각을 연결한 축이 진행 방향과 다를 수 있다.
    # 평균 이동 방향과 비슷한 과거 관측으로만 현재 뒤판의 위치를 예측한다.
    xy = np.column_stack((x, y))
    dt = t - t.mean()
    mean = dt @ xy / (dt @ dt)
    if not 3. < math.hypot(*mean) < 15.:
        return obj
    course = math.atan2(mean[1], mean[0])
    offset = np.arctan2(np.sin(heading-course), np.cos(heading-course))
    good = np.abs(offset) < .22
    good[-1] = False
    d = t[good]
    if (len(d) < 6 or d[-1] < -.1500001 or d[-1]-d[0] < .35-1e-7
            or not moving[good].any()):
        return obj

    # 불규칙한 시각에도 현재 위치·속도·가속도를 함께 구한다.
    basis = np.column_stack((np.ones_like(d), d, .5*d**2))
    coeff = np.linalg.lstsq(basis, xy[good], rcond=None)[0]
    rear, velocity, accel = coeff
    speed = math.hypot(*velocity)
    residual = xy[good] - basis @ coeff
    if (not 3. < speed < 15. or math.hypot(*accel) > 7.
            or np.mean(np.sum(residual**2, axis=1)) > .1**2):
        return obj

    # 회전하는 차의 뒷면보다 중심의 진행 방향이 회전율×반길이/속력만큼 앞선다.
    rate = (velocity[0]*accel[1] - velocity[1]*accel[0]) / speed**2
    if abs(rate) > .6:
        return obj
    heading_now = math.atan2(velocity[1], velocity[0]) + .5*max(length[good])*rate/speed
    recent = course + np.median(offset[good & (t >= -.4)])
    diff = math.remainder(recent-heading_now, math.tau)
    if abs(diff) > .22:
        return obj
    angle = heading_now + .5*diff
    yaw = math.remainder(angle-pose[3], math.tau)
    error = abs(math.remainder(angle-heading[-1], math.tau))
    if abs(yaw) > .85 or error > .8:
        return obj

    u, v = math.cos(yaw), math.sin(yaw)
    measured = [speed*u, speed*v, 0.]
    # 유효한 속도가 크게 다르면 횡단 중이거나 다른 차량일 수 있다.
    if obj['velocity_valid'] and math.dist(obj['velocity_mps'], measured) > 3.:
        return obj
    distance = math.dist(rear, xy[-1])
    if error < .24:
        # 방향이 돌아온 다음에도 중심 추적기가 다시 세 장을 모으는 동안
        # 뒤판 관측이 예측과 한 격자 정도 안에서 맞으면 속도만 복구한다.
        if obj['velocity_valid'] or distance > .25:
            return obj
        return dict(obj, velocity_mps=measured, velocity_valid=True)
    if distance > .65:
        return obj

    # 가려진 차체의 길이와 폭은 최근 정상 관측을 쓰되 현재 치수를 줄이지 않는다.
    size = [float(max(length[-1], max(length[good]))),
            float(max(width[-1], max(width[good]))), obj['size_m'][2]]
    dx, dy = rear - pose[:2]
    c, s = math.cos(pose[3]), math.sin(pose[3])
    center = [float(c*dx+s*dy + size[0]*u/2), float(c*dy-s*dx + size[0]*v/2),
              obj['center'][2]]
    if math.dist(center, obj['center']) > 1.2:
        return obj
    if obj['velocity_valid'] and math.dist(obj['velocity_mps'], measured) < 1.:
        measured = obj['velocity_mps']
    return dict(obj, yaw=yaw, center=center, size_m=size,
                velocity_mps=measured, velocity_valid=True)


class RearBoxes:
    def __init__(self):
        self.histories = []

    def correct(self, objects, stamp, pose, observed=None):
        histories = [h for h in self.histories if 0 < stamp-h[-1][0] <= .1500001]
        yaw = pose[3]
        c, s = math.cos(yaw), math.sin(yaw)
        samples = []
        for i, obj in enumerate(objects):
            # 추적기의 외삽값으로 다시 속도를 추정하지 않는다.
            if observed is not None and obj['track_id'] not in observed:
                continue
            if obj['classification'] != 'VEHICLE' or obj['confidence'] < .9:
                continue
            x, y, _ = obj['center']
            length, width, height = obj['size_m']
            angle = math.remainder(obj['yaw'], math.pi)
            if not (x > 4. and abs(y) > 1.8 and math.hypot(x, y) < 22.
                    and 2. <= length <= 5.5 and 1.25 <= width <= 2.4
                    and .75 < height < 1.8 and abs(angle) <= .95):
                continue
            heading = yaw + angle
            rx = pose[0] + c*x - s*y - length*.5*math.cos(heading)
            ry = pose[1] + s*x + c*y - length*.5*math.sin(heading)
            moving = obj['velocity_valid'] and obj['velocity_mps'][0] > 2.
            sample = stamp, rx, ry, heading, length, width, yaw, moving
            # 중심이 튀어 ID가 바뀌어도 뒤판이 이어지는지 별도로 추적한다.
            # 같은 과거 관측에 두 후보가 닿거나 그 반대면 새로 시작한다.
            matches = [j for j, h in enumerate(histories)
                       if math.dist(h[-1][1:3], (rx, ry)) <= .6+15*(stamp-h[-1][0])
                       and abs(h[-1][5]-width) <= .5]
            samples.append((i, sample, matches))

        for i, sample, matches in samples:
            if len(matches) == 1 and sum(matches[0] in m for _, _, m in samples) == 1:
                history = histories[matches[0]]
            else:
                history = []
                histories.append(history)
            history.append(sample)
            while stamp-history[0][0] > .7500001:
                history.pop(0)
            obj = objects[i]
            if len(history) >= 7 and (not obj['velocity_valid'] or sample[-1]):
                objects[i] = _estimate(history, obj, pose)
        self.histories = histories
