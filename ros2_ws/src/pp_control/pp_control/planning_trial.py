"""Scripted decision requests for integration testing, not perception results."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Decision:
    phase: str
    speed: float
    mode: str = 'FOLLOW'
    publish: bool = True


class PlanningTrial:
    """Advance only after measured speeds/stops, with bounded failure time."""
    def __init__(self):
        self.phase = 'WARMUP_STOP'
        self.entered = self.started = self.steady_since = None

    def enter(self, phase, now):
        self.phase, self.entered, self.steady_since = phase, now, None

    def held(self, condition, now, duration):
        if not condition:
            self.steady_since = None
            return False
        if self.steady_since is None:
            self.steady_since = now
        return now-self.steady_since >= duration

    def update(self, now, speed, route_phase, route_cap, curvature):
        if self.started is None:
            self.started = self.entered = now
        if self.phase in ('PLANNING_DROPOUT', 'COMMAND_ABORT'):
            return self.decision(route_cap, now)
        if (not all(math.isfinite(v) for v in (now, speed, route_cap, curvature))
                or speed < 0 or route_phase in ('ROUTE_ABORT', 'ROUTE_TIMEOUT', 'ROUTE_COMPLETE')
                or now-self.started > 120 or now-self.entered > 45):
            self.enter('COMMAND_ABORT', now)
        elif self.phase == 'WARMUP_STOP' and now-self.entered >= 2:
            self.enter('COMMAND_CRUISE_60', now)
        elif self.phase == 'COMMAND_CRUISE_60' and self.held(58/3.6 <= speed <= 62/3.6, now, .5):
            self.enter('COMMAND_SLOW_30', now)
        elif self.phase == 'COMMAND_SLOW_30' and self.held(28/3.6 <= speed <= 32/3.6, now, 1.1):
            self.enter('COMMAND_APPROACH_STOP', now)
        elif self.phase == 'COMMAND_APPROACH_STOP' and speed < .2 and now-self.entered > 5.6:
            self.enter('COMMAND_HOLD_STOP', now)
        elif self.phase == 'COMMAND_HOLD_STOP' and self.held(speed < .2, now, 3.1):
            self.enter('COMMAND_RESUME', now)
        elif self.phase == 'COMMAND_RESUME' and self.held(speed >= 28/3.6 and abs(curvature) < .003, now, .5):
            self.enter('COMMAND_EMERGENCY', now)
        elif self.phase == 'COMMAND_EMERGENCY' and self.held(speed < .2, now, 2.1):
            self.enter('COMMAND_RESUME_DROPOUT', now)
        elif self.phase == 'COMMAND_RESUME_DROPOUT' and self.held(speed >= 20/3.6 and abs(curvature) < .003, now, .5):
            self.enter('PLANNING_DROPOUT', now)
        return self.decision(route_cap, now)

    def decision(self, route_cap, now):
        if self.phase == 'PLANNING_DROPOUT':
            return Decision(self.phase, 0., 'STOP', publish=False)
        if self.phase == 'COMMAND_EMERGENCY':
            return Decision(self.phase, 0., 'EMERGENCY_BRAKE')
        if self.phase in ('WARMUP_STOP', 'COMMAND_HOLD_STOP', 'COMMAND_ABORT'):
            return Decision(self.phase, 0., 'STOP')
        if self.phase == 'COMMAND_APPROACH_STOP':
            target = max(0., 30/3.6-1.5*(now-self.entered))
            return Decision(self.phase, min(route_cap, target), 'CAUTIOUS' if target > 0 else 'STOP')
        limit = 60/3.6 if self.phase == 'COMMAND_CRUISE_60' else 30/3.6
        return Decision(self.phase, min(route_cap, limit),
                        'CAUTIOUS' if self.phase == 'COMMAND_SLOW_30' else 'FOLLOW')


def longest_span(rows, condition):
    start = previous = None
    longest = 0.
    for row in rows:
        now = float(row['sim_time'])
        if not condition(row):
            start = previous = None
            continue
        if start is None or previous is None or not 0 < now-previous < .075:
            start = now
        longest = max(longest, now-start)
        previous = now
    return longest


def evaluate_planning_trial(rows, plans):
    fields = ('sim_time', 'speed_mps', 'throttle', 'brake', 'cross_track_m',
              'route_curvature_1pm', 'collisions', 'source_plan_id', 'hazard_lights')
    try:
        valid = bool(rows) and bool(plans) and all(math.isfinite(float(r[k])) for r in rows for k in fields)
        valid = valid and all(0 < float(b['sim_time'])-float(a['sim_time']) < .075 for a, b in zip(rows, rows[1:]))
        valid = valid and all(float(r[k]) >= 0 for r in rows for k in ('speed_mps', 'collisions', 'cross_track_m'))
        valid = valid and all(math.isfinite(float(p[k])) for p in plans for k in ('stamp', 'plan_id', 'mode'))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        return {'valid_telemetry_and_plans': False}, {}
    grouped = lambda phase: [r for r in rows if r['phase'] == phase]
    stopped = lambda r: float(r['speed_mps']) < .2
    emergency = [p for p in plans if int(p['mode']) == 5]
    emergency_ids = {int(p['plan_id']) for p in emergency}
    braking = [r for r in rows if int(r['source_plan_id']) in emergency_ids
               and r['reason'] == 'planning_emergency_stop' and float(r['brake']) >= .99
               and float(r['throttle']) == 0 and int(r['hazard_lights']) == 1]
    reaction = float(braking[0]['sim_time'])-float(emergency[0]['stamp']) if braking and emergency else None
    dropout = grouped('PLANNING_DROPOUT')
    checks = {
        'valid_telemetry_and_plans': True,
        'cruise_reached_60': any(58 <= float(r['speed_mps'])*3.6 <= 62 for r in grouped('COMMAND_CRUISE_60')),
        'slow_30_held': longest_span(grouped('COMMAND_SLOW_30'), lambda r: 28 <= float(r['speed_mps'])*3.6 <= 32) >= 1.,
        'normal_stop_held_3s': longest_span(grouped('COMMAND_HOLD_STOP'), stopped) >= 3.,
        'resumed_after_stop': any(float(r['speed_mps'])*3.6 >= 28 for r in grouped('COMMAND_RESUME')),
        'emergency_brake_within_300ms': reaction is not None and 0 <= reaction <= .3,
        'emergency_stopped_2s': longest_span(grouped('COMMAND_EMERGENCY'), stopped) >= 2.,
        'resumed_before_dropout': any(float(r['speed_mps'])*3.6 >= 20 for r in grouped('COMMAND_RESUME_DROPOUT')),
        'dropout_detected': any(r['reason'] in ('planning_expired', 'planning_wall_timeout')
                                and float(r['brake']) >= .99 and float(r['throttle']) == 0 for r in dropout),
        'dropout_stopped': longest_span(dropout, stopped) >= 1. and bool(dropout) and stopped(dropout[-1]),
        'no_collision': max(int(r['collisions']) for r in rows) == 0,
        'speed_within_65': max(float(r['speed_mps']) for r in rows) <= 65/3.6,
        'lane_center_within_075m': max(float(r['cross_track_m']) for r in rows) <= .75,
        'no_abort_or_guard': not any(r['phase'] in ('COMMAND_ABORT', 'INPUT_STALE') or
            r['reason'].startswith(('demo_', 'collision_', 'planning_multiple')) for r in rows),
        'decision_modes_seen': {0, 1, 2, 5} <= {int(p['mode']) for p in plans},
    }
    return checks, {
        'peak_speed_kmh': max(float(r['speed_mps'])*3.6 for r in rows),
        'max_cross_track_m': max(float(r['cross_track_m']) for r in rows),
        'final_speed_kmh': float(rows[-1]['speed_mps'])*3.6,
        'emergency_command_to_brake_s': reaction,
    }
