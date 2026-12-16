"""주행 로그의 신호 소비 시각과 황색 딜레마존 거리. 실행/통신 없이 읽기만 한다."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

from pbb_planning.hdmap import load_route
from pbb_planning.signals import Lights
from review_v3 import ROOT, recorded_message


def read(path):
    return [json.loads(s) for s in path.open()]


def inspect(folder, route):
    plans, observations = read(folder/'planning.jsonl'), read(folder/'perception.jsonl')
    by_id = {r['sequence_id']: r for r in observations}
    telemetry = list(csv.DictReader((folder/'telemetry.csv').open()))
    times = [float(r['sim_time']) for r in telemetry]
    obs_times = [r['stamp'] for r in observations]
    raw_signals = json.loads((ROOT/'config/traffic_lights.json').read_text())['lights']
    lights = Lights()
    events = []
    for plan in plans:
        row = by_id.get(plan['source_perception_id'])
        if row is None or plan['s'] is None:
            continue
        # 이 녹화에는 신호보다 우선하는 장애물·회피 계획이 없음. 그 경우는 재구성하지 않는다.
        if plan['reason'] not in ('FOLLOW','LANE_WEAK','LANE_LOST','NARROW_ROAD','RED_LIGHT','YELLOW_LIGHT','LIGHT_UNKNOWN','ROUTE_END'):
            continue
        ti = bisect_right(times, plan['stamp']+.0005)-1
        speed = float(telemetry[max(0, ti)]['speed_mps'])
        # 같은 선에서 초록 통과 중 실제 노랑으로 바뀌는 경우도 황색 결정이다.
        previous = lights.passing if lights.green is None else None
        decision = lights.check(route, plan['s'], speed, recorded_message(row).traffic_light,
                                plan['stamp'], 30/3.6)
        if lights.passing is not None and lights.green is None and lights.passing != previous:
            signal = next(s for s in route.signals if s.s == lights.passing)
            first = next(r for r in observations if r['traffic_light']['signal_id'] == signal.signal_id
                         and r['traffic_light']['state'] == 'YELLOW' and r['stamp'] <= plan['stamp']+1e-7)
            before = [r for r in observations if r['stamp'] < first['stamp'] and r['traffic_light']['signal_id'] == signal.signal_id]
            distance = signal.s-plan['s']
            events.append(dict(signal_id=signal.signal_id, projected_stop_line_s=signal.s,
                               first_yellow_message_stamp=first['stamp'], first_yellow_light_stamp=first['traffic_light']['stamp'],
                               last_prior_message_stamp=before[-1]['stamp'], last_prior_state=before[-1]['traffic_light']['state'],
                               consumed_plan_stamp=plan['stamp'], source_perception_id=plan['source_perception_id'],
                               consumed_light_stamp=row['traffic_light']['stamp'], plan_reason=plan['reason'],
                               ego_s=plan['s'], speed_mps=speed, distance_to_line_m=distance,
                               distance_to_stop_goal_m=distance-3.2, distance_from_front_bumper_m=distance-2.45,
                               yellow_stop_threshold_m=3.2+.25*speed+speed**2/5,
                               reaction_plus_braking_distance_m=.25*speed+speed**2/5,
                               reproduced_decision=decision, passing_latch_set=True))
    for event in events:
        raw = next(s for s in raw_signals if s['opendrive_id'] == event['signal_id'])
        stop = raw['stop_line']
        crossing = None
        proxy_crossing = None
        previous = None
        for row in telemetry:
            yaw = float(row['yaw'])
            front = (float(row['x'])+2.45*math.cos(yaw), float(row['y'])+2.45*math.sin(yaw))
            remaining = ((stop['x']-front[0])*math.cos(stop['yaw'])
                         +(stop['y']-front[1])*math.sin(stop['yaw']))
            near = abs(float(row['route_s'])-raw['route_s_stop_line']) < 8
            if near and previous is not None and previous > 0 >= remaining and crossing is None:
                crossing = dict(stamp=float(row['sim_time']), route_s=float(row['route_s']),
                                speed_mps=float(row['speed_mps']), signed_front_distance_m=remaining)
            if near and float(row['route_s'])+2.45 >= raw['route_s_stop_line'] and proxy_crossing is None:
                proxy_crossing = dict(stamp=float(row['sim_time']), route_s=float(row['route_s']))
            previous = remaining
        for c in (crossing, proxy_crossing):
            latest = observations[max(0,bisect_right(obs_times,c['stamp']+.0005)-1)]
            c['latest_light'] = latest['traffic_light']
        event['coordinate_front_crossing'] = crossing
        event['rounded_s_proxy_front_crossing'] = proxy_crossing
        event['rounded_config_stop_line_s'] = raw['route_s_stop_line']
        event['coordinate_crossing_after_first_yellow_s'] = crossing['stamp']-event['first_yellow_message_stamp']
    files = [folder/'planning.jsonl',folder/'perception.jsonl',folder/'telemetry.csv',ROOT/'config/traffic_lights.json',
             ROOT/'config/route.json',ROOT/'ros2_ws/src/pbb_planning/pbb_planning/signals.py',Path(__file__)]
    return dict(run=str(folder.relative_to(ROOT)), approx_front_bumper_m=2.45,
                telemetry_timestamp_rounding_s=.001, telemetry_speed_precision_mps=.001,
                signal_onset_is_first_received_valid_yellow_not_world_transition=True,
                reasons=dict(Counter(p['reason'] for p in plans)), yellow_passes=events,
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    route = load_route(ROOT/'config',json.loads((ROOT/'config/planning.json').read_text())['xodr'])
    result = inspect(ROOT/'runs/orch_full1_20261215_204333',route)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['yellow_passes'],indent=2))


if __name__ == '__main__':
    main()
