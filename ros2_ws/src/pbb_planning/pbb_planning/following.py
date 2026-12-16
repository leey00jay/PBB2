"""경로 위 앞차 및 교차로 횡단 차량의 속도·정지 제약."""
from collections import Counter, deque
from dataclasses import dataclass
import math
from statistics import median


@dataclass(frozen=True)
class Vehicle:
    track: int
    rear: float       # 경로에 투영한 가까운 면 s
    speed: float
    crossing: bool

    @property
    def stop_s(self):
        # 원점~앞범퍼 2.5m. 대기열에서는 범퍼 간 7.2m, 교차 통로 앞에서는 4m.
        return self.rear-2.5-(4. if self.crossing else 7.2)


class Following:
    def __init__(self):
        self.scans = deque(maxlen=9)
        self.vehicle = None
        self.seen = -math.inf
        self.last = -math.inf
        self.target = 0.

    def candidate(self, b, road, stamp, age):
        samples = [(t, *scan[b.track]) for t, scan in self.scans
                   if 0. <= stamp-t <= .4+1e-7 and b.track in scan]
        known = self.vehicle and self.vehicle.track == b.track
        if len(samples) < 2 or stamp-samples[-2][0] > (.3 if known else .15)+1e-7:
            return None
        first, last = samples[0], samples[-1]
        dt = last[0]-first[0]
        if dt < .04:
            return None
        along = (last[1]-first[1])/dt
        lateral = (last[2]-first[2])/dt
        rear = last[1]-b.half_length
        # 길가 고정물의 한두 장 중심 흔들림을 횡단으로 보지 않는다.
        transverse = b.half_width > b.half_length
        across = (abs(lateral) > max(1., abs(along))
                  and (abs(last[2]-first[2]) >= .5 or lateral*b.vd > 1.))
        if road.junction and (across or transverse or (known and self.vehicle.crossing)):
            edge = abs(b.d)-b.half_width-1.2
            # 차체 통로를 점유 중이거나 3초 안에 진입할 때만 기다린다.
            if edge <= 0. or (across and b.d*lateral < 0. and edge <= 3.*abs(lateral)):
                return Vehicle(b.track, rear, 0., True)
            return None
        # 두 관측에서 모두 차로 중심부에 있어야 한다. 갓길 주차열은 제외한다.
        if max(abs(last[2]), abs(samples[-2][2])) > min(1.3, road.width*.4):
            return None
        if b.vs < -1. and not (known and along >= -.5):
            return None
        # 관측 위치 차분이 주 근거다. 속도 중앙값의 보정은 ±0.2m/s로 한정한다.
        measured = median(row[3] for row in samples)
        speed = along+max(-.2, min(.2, .2*(measured-along)))
        if speed < .35:
            speed = 0.
        return Vehicle(b.track, rear+age*speed, speed, False)

    def observe(self, route, objects, stamp, now, s):
        # 속도 오차가 위치 차분에 다시 들어가지 않게 관측 시각으로 되돌린다.
        age = now-stamp
        cars = [b for b in objects if b.kind == 1 and 0. < b.s-s < 55.]
        # 한 스캔에 같은 번호가 여러 개면 어느 상자의 위치가 이어지는지 알 수 없다.
        counts = Counter(b.track for b in cars)
        cars = [b for b in cars if counts[b.track] == 1]
        if not self.scans or stamp > self.scans[-1][0]:
            self.scans.append((stamp, {b.track: (b.s-age*b.vs, b.d-age*b.vd, b.vs)
                                        for b in cars}))
        previous = self.vehicle
        choices = [self.candidate(b, route.road(b.s), stamp, age) for b in cars]
        nearest = min(filter(None, choices), key=lambda v: v.rear, default=None)
        # 한두 장 누락되면 마지막 위치에서 더 진행하지 않는다고 본다.
        if (previous and now-self.seen <= .3 and previous.rear > s
                and (not nearest or nearest.rear > previous.rear+2.)
                and not counts[previous.track]):
            return
        self.vehicle = nearest
        if nearest:
            self.seen = stamp

    def limit(self, s, speed, now, cruise, *, steady=False):
        """평소 감속은 2.4m/s² 이하. 가까운 위험은 별도의 긴급제동이 우선한다."""
        car = self.vehicle
        if not car:
            self.last = -math.inf
            return cruise, None
        remaining = car.stop_s-s
        gap = car.rear-s-2.5
        # 2초 간격과 저속 8m 이상을 목표로 하고 정차할 때만 7.2m까지 접근한다.
        lead = car.speed
        # 제어가 명령을 받을 때까지 최대 4틱 동안 더 가까워질 거리를 반영한다.
        usable = remaining-.2*max(0., speed-lead)
        approach = math.sqrt(lead*lead+2.2*max(0., usable))
        desired = min(max(0., (gap-1.4)/2.),
                      max(0., lead+.7*(remaining-min(1.6, lead))), approach)
        # 마지막 저속 구간에는 제어의 정지 유지 범위(0.5m)와 명령 지연을 남긴다.
        if not lead and remaining <= (.8 if speed < .2 else .75):
            desired = 0.
        dt = now-self.last
        if not 0. < dt <= .15:
            self.target, dt = speed, .05
            # 결빙 구간 정속 중 멀어지는 차를 새로 잡았을 때 실속도부터
            # 다시 가속하는 목표를 만들지 않는다. 실제 간격 제약은 그대로 적용한다.
            if steady and lead >= cruise and desired >= cruise and speed <= cruise:
                self.target = cruise
        target = max(self.target-2.4*dt, min(self.target+2.*dt, desired))
        if not desired and speed < .1:
            target = 0.
        self.last, self.target = now, min(target, cruise)
        # 제어가 1.1m/s² 정지 곡선을 즉시 적용하므로 먼저 정상 감속으로 연결한다.
        stop = not lead and (target <= approach+1e-6 or remaining <= 0.)
        return self.target, car.stop_s if stop else None
