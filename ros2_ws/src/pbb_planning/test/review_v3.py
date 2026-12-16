"""저장 v3 입력 검수. 궤적은 고정하고 정답 대조는 계획 출력 뒤 평가에만 쓴다."""
import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np

from pbb_planning.hdmap import load_route
from pbb_planning.planner import Planner, Pose
from pbb_planning.traffic import boxes, urgent
from replay_detections import detection
from samples import header, perception

ROOT = Path(__file__).resolve().parents[4]
COLORS = ('UNKNOWN', 'RED', 'YELLOW', 'GREEN')
STATUS = ('UNKNOWN', 'OK', 'STALE', 'FAILED')


def recorded_message(row, simplified=False):
    scan, light = row['obstacles'], row['traffic_light']
    msg = perception(row['stamp'], [detection(o) for o in scan['obstacles']],
                     color=COLORS.index(light['state']), light_id=light['signal_id'])
    msg.header = header(row['stamp'], row['frame_id'])
    msg.sequence_id = row['sequence_id']
    for target, part in ((msg.obstacles, scan), (msg.traffic_light, light), (msg.lane, row['lane'])):
        target.header = header(part['stamp'], 'map' if part['source'] == 'v2x' else 'base_link')
        target.valid, target.source = part['valid'], part['source']
    msg.traffic_light.relevant_to_ego = light['relevant_to_ego']
    msg.traffic_light.confidence = light['confidence']
    lane = row['lane']
    msg.lane.confidence, msg.lane.width_m = lane['confidence'], lane['width_m']
    msg.lane.centerline = [NS(x=x, y=y, z=0.) for x, y in lane['centerline']]
    if simplified:
        msg.lane.valid = False
    msg.sensors = [NS(sensor_name=s['sensor_name'], status=STATUS.index(s['status']))
                   for s in row['sensors']]
    return msg


def nearest_truth(raw, pose, truth, route):
    # 평가 전용: 계획에 이 결과나 groundtruth를 되돌려 넣지 않는다.
    x, y = pose.world(*raw['center'][:2])
    actor = min(truth['actors'], key=lambda a: math.hypot(a['x']-x, a['y']-y), default=None)
    if actor is None:
        return None
    s, d = route.project(actor['x'], actor['y'])
    tx, ty = route.tangent[route.index(s)]
    angle = actor['yaw']-math.atan2(ty, tx)
    half = .5*(abs(math.sin(angle))*actor['size_m'][0]+abs(math.cos(angle))*actor['size_m'][1])
    return dict(id=actor['id'], role=actor['role'], kind=actor['class'],
                distance_m=math.hypot(actor['x']-x, actor['y']-y),
                x=actor['x'], y=actor['y'], yaw=actor['yaw'], size_m=actor['size_m'],
                route_s=s, route_d=d, route_half_width=half,
                corridor_lateral_clearance_m=abs(d)-half-1.2)


def replay(name, route, normal_kmh, output, simplified=False, detections=None):
    folder = ROOT/'data/recordings'/('rec_'+name)
    detections = detections or ROOT/'runs/perception'/(name+'-v3.jsonl')
    poses = [json.loads(s) for s in (folder/'odometry.jsonl').open()]
    truths = [json.loads(s) for s in (folder/'groundtruth.jsonl').open()]
    truth_times = [r['stamp'] for r in truths]
    planner = Planner(route, normal_kmh)
    counts, classes, direct_classes = Counter(), Counter(), Counter()
    trace, episodes, costs = [], [], []
    pose_index = 0
    episode = None
    started = time.perf_counter()
    for line in detections.open():
        row = json.loads(line)
        now = row['stamp']
        while pose_index < len(poses) and poses[pose_index]['stamp'] <= now+1e-7:
            p = poses[pose_index]
            planner.on_pose(Pose(p['stamp'], p['x'], p['y'], p['yaw'], math.hypot(p['vx'], p['vy'])))
            pose_index += 1
        msg = recorded_message(row, simplified)
        planner.on_perception(msg)
        t = time.perf_counter()
        result = planner.step(now)
        costs.append((time.perf_counter()-t)*1000)
        counts[result.reason] += 1
        record = dict(stamp=now, sequence_id=row['sequence_id'], s=planner.s, d=planner.d,
                      speed_mps=planner.pose.speed, reason=result.reason, path_source=result.source,
                      target_speed_mps=result.speed, emergency=result.emergency, horn=result.horn, hits=[])
        if result.emergency:
            objects = boxes(msg.obstacles, planner.history, route, planner.s, now)
            hits = urgent(objects, planner.s, planner.d, max(planner.pose.speed, planner.brake_speed),
                          planner.shift, route, planner.scans, planner.stable_edges)
            record['brake_phase'] = 'direct_hazard' if hits else 'clearance_hold'
            classes[record['brake_phase']] += 1
            raw_by_id = {o['track_id']: o for o in row['obstacles']['obstacles']}
            pose = planner.history.at(row['obstacles']['stamp'])
            truth = truths[max(0, bisect_right(truth_times, now+1e-7)-1)]
            for box in hits:
                raw = raw_by_id[box.track]
                gap = box.s-planner.s-2.5-box.half_length
                left, right = max(planner.s, planner.s+gap), max(max(planner.s, planner.s+gap), box.s+box.half_length+2.5)
                centers = [planner.shift(left), planner.shift(right)] if planner.shift else [0.]
                if gap <= 0:
                    centers.append(planner.d)
                margin = 1.2+box.half_width
                category = 'current_corridor' if min(centers)-margin <= box.d <= max(centers)+margin else 'predicted_crossing'
                direct_classes[category] += 1
                record['hits'].append(dict(box=asdict(box), raw=raw, gap_m=gap, mechanism=category,
                                           stopping_m=.25*planner.brake_speed+planner.brake_speed**2/10+2,
                                           nearest_truth=nearest_truth(raw, pose, truth, route)))
            if episode is None:
                episode = dict(start=now, start_s=planner.s, direct_frames=0, hold_frames=0, tracks=set())
                episodes.append(episode)
            episode['end'], episode['end_s'] = now, planner.s
            episode['direct_frames' if hits else 'hold_frames'] += 1
            episode['tracks'].update(b.track for b in hits)
        else:
            episode = None
        trace.append(record)
    for e in episodes:
        e['tracks'] = sorted(e['tracks'])
        e['sample_span_s'] = e['end']-e['start']
    if not simplified:
        output.with_name(output.name+'_'+name+'.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trace))
    return dict(messages=len(trace), reasons=dict(counts), emergency_frames=dict(classes),
                direct_hazard_box_observations=dict(direct_classes), episodes=episodes,
                total_episode_count=len(episodes), elapsed_wall_s=time.perf_counter()-started,
                step_ms=dict(zip(('median','p95','max'), np.percentile(costs,[50,95,100]).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'config/planning.json').read_text())
    route = load_route(ROOT/'config', cfg['xodr'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inputs = list((ROOT/'ros2_ws/src/pbb_planning/pbb_planning').glob('*.py'))
    inputs += [ROOT/'config/planning.json', ROOT/'config/route.json', ROOT/'config/traffic_lights.json', Path(__file__)]
    for name in ('day','rain_night'):
        inputs += [ROOT/'runs/perception'/(name+'-v3.jsonl')]
        inputs += [ROOT/'data/recordings'/('rec_'+name)/f for f in ('odometry.jsonl','groundtruth.jsonl')]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), fixed_recorded_trajectory=True,
                   groundtruth_used_only_after_planning=True, ros_or_carla_network=False,
                   hashes=hashes, full={}, simplified={})
    for name in ('day','rain_night'):
        summary['full'][name] = replay(name, route, cfg['normal_speed_kmh'], args.output)
        summary['simplified'][name] = replay(name, route, cfg['normal_speed_kmh'], args.output, True)
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:{n:{a:v for a,v in r.items() if a!='episodes'} for n,r in summary[k].items()}
                      for k in ('full','simplified')}, indent=2))


if __name__ == '__main__':
    main()
