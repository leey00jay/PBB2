"""Town10HD commissioning route and speed envelope. No traffic-light truth."""
from bisect import bisect_right
from dataclasses import dataclass
import math

from .speed_trial import TARGET_MPS, LIMIT_MPS
from .lateral import CURVE_TARGET_ACCEL_MPS2


def validate_corner_speed(value):
    if not math.isfinite(value) or not 0 <= value <= 60:
        raise ValueError('corner_speed_kmh must be 0 (curvature-based) or greater than 0 and at most 60')
    return float(value)


def build_town_route(road_map):
    """Deterministic ~520 m route, using 500 one-metre waypoint advances."""
    start = road_map.get_waypoint_xodr(18, -1, 5.0)
    if start is None:
        raise ValueError('Town10HD route start road=18 lane=-1 s=5 is missing')
    route = [start]
    for _ in range(500):
        current = route[-1]
        def turn(w):
            return abs((w.transform.rotation.yaw-current.transform.rotation.yaw+180) % 360-180)
        choices = [w for w in current.next(1.0) if w.lane_width >= 3.2 and turn(w) < 20]
        if not choices:
            raise ValueError('Town10HD route has no continuous wide driving lane')
        nxt = min(choices, key=lambda w: (turn(w), w.road_id, w.lane_id, w.s))
        distance = current.transform.location.distance(nxt.transform.location)
        if not 0.5 <= distance <= 1.5:
            raise ValueError('Discontinuous Town10HD route')
        route.append(nxt)
    return route


@dataclass(frozen=True)
class RoutePosition:
    index: int
    progress: float
    remaining: float
    cross_track: float
    curvature: float


class RouteGeometry:
    def __init__(self, points, corner_speed_kmh=0.0, fixed_corner_speed=False):
        self.corner_speed_kmh = validate_corner_speed(corner_speed_kmh)
        self.fixed_corner_speed = fixed_corner_speed
        if fixed_corner_speed and not self.corner_speed_kmh:
            raise ValueError('Fixed corner experiment requires a positive corner_speed_kmh')
        self.points = [tuple(p) for p in points]
        if len(points) < 3 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points):
            raise ValueError('Route needs at least three finite XY points')
        self.s = [0.0]
        for a, b in zip(points, points[1:]):
            distance = math.dist(a, b)
            if not .01 < distance < 5:
                raise ValueError('Invalid route spacing')
            self.s.append(self.s[-1]+distance)
        self.curvatures = []
        for i in range(len(points)):
            a, b, c = points[max(0, i-2)], points[i], points[min(len(points)-1, i+2)]
            cross = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
            denominator = math.dist(a, b)*math.dist(b, c)*math.dist(a, c)
            self.curvatures.append(2*cross/denominator if denominator > 1e-6 else 0.0)
        # Baseline/capture mode honours the curvature envelope. Fixed speed
        # is only used by the explicitly paired steering-angle experiment.
        self.speeds = [min(TARGET_MPS, math.sqrt(CURVE_TARGET_ACCEL_MPS2/max(abs(k), 1e-6)))
                       for k in self.curvatures]
        if self.fixed_corner_speed:
            self.speeds = [self.corner_speed_kmh/3.6 if abs(k) > .01 else TARGET_MPS
                           for k in self.curvatures]
        elif self.corner_speed_kmh:
            self.speeds = [min(v, self.corner_speed_kmh/3.6) if abs(k) > .01 else v
                           for v, k in zip(self.speeds, self.curvatures)]
        self.speeds[-1] = 0.0
        for i in range(len(points)-2, -1, -1):
            self.speeds[i] = min(self.speeds[i], math.sqrt(
                self.speeds[i+1]**2 + 2*1.5*(self.s[i+1]-self.s[i])))
        self.index = 0
        self.progress = 0.0

    @property
    def length(self):
        return self.s[-1]

    def locate(self, x, y):
        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError('Nonfinite route position')
        # Restrict search to the current part of the route, so crossing or
        # parallel streets later in the route cannot steal the nearest point.
        candidates = []
        for i in range(max(0, self.index-3), min(len(self.points)-1, self.index+31)):
            a, b = self.points[i:i+2]
            dx, dy = b[0]-a[0], b[1]-a[1]
            t = max(0.0, min(1.0, ((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy)))
            distance = math.hypot(x-a[0]-t*dx, y-a[1]-t*dy)
            candidates.append((distance, i, self.s[i]+t*(self.s[i+1]-self.s[i])))
        error, index, progress = min(candidates)
        self.index = max(self.index, index)
        self.progress = max(self.progress, progress)
        return RoutePosition(index, self.progress, max(0.0, self.length-self.progress),
                             error, self.curvatures[index])

    def speed_at(self, progress):
        i = min(len(self.s)-2, max(0, bisect_right(self.s, progress)-1))
        t = max(0.0, min(1.0, (progress-self.s[i])/(self.s[i+1]-self.s[i])))
        return self.speeds[i]*(1-t)+self.speeds[i+1]*t


class TownTrial:
    def __init__(self, points, corner_speed_kmh=0.0, fixed_corner_speed=False):
        self.geometry = RouteGeometry(points, corner_speed_kmh=corner_speed_kmh,
                                      fixed_corner_speed=fixed_corner_speed)
        self.started = None
        self.finished = None
        self.position = None

    def update(self, now, speed, x, y):
        self.position = p = self.geometry.locate(x, y)
        if self.started is None:
            self.started = now
        if self.finished:
            return self.finished, 0.0
        if p.cross_track > 1.25:
            self.finished = 'ROUTE_ABORT'
        elif p.remaining <= 3.0 and speed < .2:
            self.finished = 'ROUTE_COMPLETE'
        elif now-self.started >= 150:
            self.finished = 'ROUTE_TIMEOUT'
        if self.finished:
            return self.finished, 0.0
        if now-self.started < 2:
            return 'WARMUP_STOP', 0.0
        if p.remaining <= 1.5:
            return 'ROUTE_STOPPING', 0.0
        # Preview covers controller/vehicle lag without forcing speed changes.
        target = self.geometry.speed_at(p.progress + max(1.0, .5*speed))
        if p.remaining < 35:
            phase = 'ROUTE_STOPPING'
        elif abs(p.curvature) > .01:
            phase = 'CURVE'
        elif target < TARGET_MPS-.5:
            phase = 'CURVE_APPROACH'
        else:
            phase = 'ROUTE_DRIVE'
        return phase, target


def evaluate_town_route(rows):
    fields = ('sim_time', 'speed_mps', 'cross_track_m', 'route_progress_m',
              'route_remaining_m', 'route_curvature_1pm', 'collisions')
    valid = bool(rows)
    try:
        valid = valid and all(math.isfinite(float(r[k])) for r in rows for k in fields)
        valid = valid and all(0 < float(b['sim_time'])-float(a['sim_time']) < .075
                              for a, b in zip(rows, rows[1:]))
        valid = valid and all(float(r[k]) >= 0 for r in rows for k in
                              ('speed_mps', 'cross_track_m', 'route_progress_m', 'route_remaining_m', 'collisions'))
    except (KeyError, ValueError, TypeError):
        valid = False
    if not valid:
        return {'valid_complete_telemetry': False}, {}
    stopped = [r for r in rows if r['phase'] == 'ROUTE_COMPLETE']
    tail = [r for r in stopped if float(r['sim_time']) >= float(stopped[-1]['sim_time'])-1] if stopped else []
    bends = [r for r in rows if abs(float(r['route_curvature_1pm'])) > .02 and float(r['speed_mps']) > 1]
    metrics = {
        'peak_speed_kmh': max(float(r['speed_mps'])*3.6 for r in rows),
        'route_progress_m': max(float(r['route_progress_m']) for r in rows),
        'remaining_m': float(rows[-1]['route_remaining_m']),
        'max_cross_track_m': max(float(r['cross_track_m']) for r in rows),
        'final_speed_kmh': float(rows[-1]['speed_mps'])*3.6,
        'peak_curve_v2k_mps2': max((float(r['speed_mps'])**2*abs(float(r['route_curvature_1pm'])) for r in bends), default=0),
    }
    checks = {
        'valid_complete_telemetry': True,
        'route_completed': bool(stopped) and float(rows[0]['route_progress_m']) <= 3
                           and metrics['route_progress_m'] >= 490 and metrics['remaining_m'] <= 3,
        'endpoint_stopped': bool(tail) and float(tail[-1]['sim_time'])-float(tail[0]['sim_time']) >= .9
                            and max(float(r['speed_mps']) for r in tail) < .2,
        'curves_traversed': len(bends) >= 100,
        'no_collision': max(int(r['collisions']) for r in rows) == 0,
        'speed_within_limit': metrics['peak_speed_kmh'] <= LIMIT_MPS*3.6,
        'lane_center_within_075m': metrics['max_cross_track_m'] <= .75,
        'curve_speed_within_limit': metrics['peak_curve_v2k_mps2'] <= 3.0,
        'no_abort_or_guard': not any(r['phase'] in ('ROUTE_ABORT', 'ROUTE_TIMEOUT') or
                                    r['reason'].startswith(('demo_', 'collision_')) for r in rows),
    }
    return checks, metrics
