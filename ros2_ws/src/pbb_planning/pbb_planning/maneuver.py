from dataclasses import dataclass
import math


def smooth(t):
    t = min(1., max(0., t))
    return t**3 * (10 + t*(-15 + 6*t))


@dataclass(frozen=True)
class Shift:
    start: float
    end: float
    distance: float
    back: float | None = None
    back_length: float = 14.
    high_speed_entry: bool = False

    def __call__(self, s):
        if self.back is not None and s >= self.back:
            return self.distance*(1-smooth((s-self.back)/self.back_length))
        return self.distance*smooth((s-self.start)/(self.end-self.start))


def shoulder_shift(route, start, end, hold_until, desired=3., back=None, back_length=14.):
    """차체 반폭 1.1m를 남기고 같은 쪽 갓길 내에서만 이동."""
    if not 0 <= start < end <= hold_until or (back is not None and back < hold_until):
        return None
    limit = hold_until if back is None else back+back_length
    if limit > route.length:
        return None
    distance = desired
    for i in range(math.ceil((limit-start)*2)+1):
        road = route.road(min(limit, start+i*.5))
        if road.junction or road.right_lane or road.shoulder <= 0.:
            return None
        distance = min(distance, road.width/2+road.shoulder-1.1)
    if distance <= 0.:
        return None
    return Shift(start, end, distance, back, back_length)


def stop_goal(route, s, shift=None):
    return route.point(s, shift(s) if shift else 0.)


def near_stop(remaining, margin, extra=0.):
    # 제어는 정지선 3.2m / 갓길 0.8m를 뺀 뒤 0.5m 안에서 정지를 유지한다.
    return remaining <= margin+.5+extra+1e-8


def approach_speed(speed, remaining, margin, stopped=False, *, decel=1.5):
    if remaining <= margin+1e-8 or (stopped and near_stop(remaining, margin)):
        return 0.
    return min(speed, math.sqrt(2*decel*(remaining-margin)))
