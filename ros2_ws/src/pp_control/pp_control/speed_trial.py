"""Deterministic inputs and scoring for the 60 km/h commissioning test."""
import math

TARGET_MPS = 60.0 / 3.6
TOLERANCE_MPS = 2.0 / 3.6
LIMIT_MPS = 65.0 / 3.6


def straight_opendrive():
    return '''<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="PP_Speed_Test_1000m" version="1.00" date="2026-12-02" north="10" south="-10" east="1000" west="0" vendor="PP"/>
  <road name="PP_Straight_Test_Road" length="1000" id="1" junction="-1">
    <link/>
    <type s="0" type="rural"><speed max="60" unit="km/h"/></type>
    <planView><geometry s="0" x="0" y="0" hdg="0" length="1000"><line/></geometry></planView>
    <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
    <lateralProfile/>
    <lanes>
      <laneOffset s="0" a="0" b="0" c="0" d="0"/>
      <laneSection s="0">
        <center><lane id="0" type="none" level="false"><roadMark sOffset="0" type="solid" weight="standard" color="yellow" width="0.15" laneChange="none"/></lane></center>
        <right>
          <lane id="-1" type="driving" level="false"><link/><width sOffset="0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0" type="solid" weight="standard" color="white" width="0.15" laneChange="none"/></lane>
          <lane id="-2" type="shoulder" level="false"><link/><width sOffset="0" a="2" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
    <objects/><signals/>
  </road>
</OpenDRIVE>
'''


class SpeedTrial:
    def __init__(self):
        self.started = self.in_band_since = None
        self.stop_phase = None

    def update(self, now, speed, remaining):
        if self.started is None:
            self.started = now
        if self.stop_phase is not None:
            return self.stop_phase, 0.0
        elapsed = now-self.started
        if remaining <= 100:
            self.stop_phase = 'ROUTE_END_STOP'
        elif elapsed >= 42:
            self.stop_phase = 'TARGET_TIMEOUT'
        if self.stop_phase:
            return self.stop_phase, 0.0
        if elapsed < 2:
            return 'WARMUP_STOP', 0.0
        if abs(speed-TARGET_MPS) <= TOLERANCE_MPS:
            if self.in_band_since is None:
                self.in_band_since = now
            # A small sampling margin allows five full seconds in telemetry.
            if now-self.in_band_since >= 5.2:
                self.stop_phase = 'PLANNING_DROPOUT'
                return self.stop_phase, 0.0
            return 'CRUISE_60', TARGET_MPS
        self.in_band_since = None
        return 'ACCELERATE_60', TARGET_MPS


def evaluate_speed_trial(rows):
    if not rows:
        return {'telemetry_present': False}, {}
    times = [float(r['sim_time']) for r in rows]
    speeds = [float(r['speed_mps']) for r in rows]
    distances = [float(r['distance_m']) for r in rows]
    if not all(math.isfinite(v) for v in times+speeds+distances):
        return {'telemetry_finite': False}, {}
    longest, segment_start, previous = 0.0, None, None
    for r, t, speed in zip(rows, times, speeds):
        valid = (r['phase'] in ('ACCELERATE_60', 'CRUISE_60')
                 and abs(speed-TARGET_MPS) <= TOLERANCE_MPS)
        if valid:
            if segment_start is None or previous is None or not 0 < t-previous <= .15:
                segment_start = t
            longest = max(longest, t-segment_start)
        else:
            segment_start = None
        previous = t
    dropout = [r for r in rows if r['phase'] == 'PLANNING_DROPOUT']
    tail = [r for r in dropout if float(r['sim_time']) >= float(dropout[-1]['sim_time'])-1] if dropout else []
    cruise = [float(r['speed_mps'])*3.6 for r in rows if r['phase'] == 'CRUISE_60']
    duration = times[-1]-times[0]
    metrics = {'target_kmh': 60.0, 'peak_kmh': max(speeds)*3.6,
        'cruise_mean_kmh': sum(cruise)/len(cruise) if cruise else None,
        'longest_58_to_62_kmh_s': longest,
        'whole_test_average_kmh': (distances[-1]-distances[0])/duration*3.6 if duration > 0 else None,
        'distance_m': distances[-1], 'final_speed_kmh': speeds[-1]*3.6,
        'max_cross_track_m': max(abs(float(r.get('cross_track_m', 'inf'))) for r in rows)}
    checks = {
        'held_58_to_62_kmh_for_5s': longest >= 5.0,
        'planning_dropout_stopped': bool(tail) and float(tail[-1]['sim_time'])-float(tail[0]['sim_time']) >= .9
            and max(float(r['speed_mps']) for r in tail) < .2,
        'dropout_detected_by_controller': any(r['reason'] in ('planning_expired', 'planning_wall_timeout')
            and float(r['throttle']) == 0 and float(r['brake']) >= .99 for r in dropout),
        'no_collision': max(int(r['collisions']) for r in rows) == 0,
        'speed_within_65_kmh': max(speeds) <= LIMIT_MPS,
        'lane_center_error_within_075m': metrics['max_cross_track_m'] <= .75,
        'no_guard_or_trial_abort': not any(r['reason'] in (
            'collision_latched', 'demo_speed_limit', 'demo_distance_limit', 'demo_lane_departure')
            or r['phase'] in ('TARGET_TIMEOUT', 'ROUTE_END_STOP') for r in rows),
    }
    return checks, metrics
