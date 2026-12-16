"""두 인지 기록을 같은 고정 궤적·판단으로 비교한다. 정답은 출력 후 평가에만 사용."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from review_v3 import ROOT, load_route, replay


def rows(path):
    return [json.loads(s) for s in path.open()]


def compare_inputs(before, after, truth):
    assert len(before) == len(after), 'Observation count changed'
    by_time = {r['stamp']: r for r in truth}
    changed = Counter()
    counts = [Counter(), Counter()]
    lost, gained = [], []
    for old, new in zip(before, after):
        assert old['stamp'] == new['stamp'], 'Observation timestamps changed'
        for field in old.keys() | new.keys():
            if field not in ('obstacles','lidar_ms','processing_ms') and old.get(field) != new.get(field):
                changed[field] += 1
        people = [a for a in by_time[old['stamp']]['actors'] if a['role'] == 'pedestrian']
        for person in people:
            if not (person['base_x'] > 0 and math.hypot(person['base_x'],person['base_y']) <= 50):
                continue
            matched = []
            for count, row in zip(counts,(old,new)):
                count['truth_front_radius50_frames'] += 1
                near = [o for o in row['obstacles']['obstacles']
                        if math.hypot(o['center'][0]-person['base_x'],o['center'][1]-person['base_y']) <= 2]
                detected = any(o['classification'] == 'PEDESTRIAN' for o in near)
                count['nearby_any_detection_frames'] += bool(near)
                count['nearby_pedestrian_detection_frames'] += detected
                matched.append(detected)
            if matched == [True,False]:
                lost.append(old['stamp'])
            elif matched == [False,True]:
                gained.append(old['stamp'])
    return dict(non_obstacle_changed_frames=dict(changed), pedestrian_association_gate_m=2,
                before=dict(counts[0]), after=dict(counts[1]), lost_pedestrian_match_stamps=lost,
                gained_pedestrian_match_stamps=gained)


def trace_summary(path):
    data = rows(path)
    hits = [(row,h) for row in data for h in row['hits']]
    count = Counter((h['nearest_truth']['role'], h['nearest_truth']['id'], h['mechanism']) for _,h in hits)
    return dict(horn_frames=sum(r['horn'] for r in data),
                nearest_truth_groups=[dict(role=role,actor_id=actor,mechanism=mechanism,count=n)
                                      for (role,actor,mechanism),n in count.items()],
                max_nearest_truth_distance_m=max((h['nearest_truth']['distance_m'] for _,h in hits),default=None),
                hits=[dict(stamp=r['stamp'],s=r['s'],track=h['box']['track'],mechanism=h['mechanism'],
                           nearest_actor=h['nearest_truth']['id'],nearest_role=h['nearest_truth']['role'],
                           d=h['box']['d'],half_width=h['box']['half_width'],vd=h['box']['vd']) for r,h in hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-day',type=Path,default=ROOT/'runs/perception/day-v3.jsonl')
    parser.add_argument('--before-rain',type=Path,default=ROOT/'runs/perception/rain_night-v3.jsonl')
    parser.add_argument('--after-day',type=Path,required=True)
    parser.add_argument('--after-rain',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'config/planning.json').read_text())
    route = load_route(ROOT/'config',cfg['xodr'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    files = [ROOT/'config/planning.json',ROOT/'config/route.json',ROOT/'config/traffic_lights.json']
    files += list((ROOT/'ros2_ws/src/pbb_planning/pbb_planning').glob('*.py'))
    files += [Path(__file__),Path(__file__).with_name('review_v3.py'),Path(__file__).with_name('samples.py'),
              Path(__file__).with_name('replay_detections.py')]
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), fixed_recorded_trajectory=True,
                  groundtruth_used_only_after_planning=True, planner_runtime_unchanged=True, results={})
    for name,before,after in [('day',args.before_day,args.after_day),('rain_night',args.before_rain,args.after_rain)]:
        folder = ROOT/'data/recordings'/('rec_'+name)
        files += [before.resolve(),after.resolve(),folder/'odometry.jsonl',folder/'groundtruth.jsonl']
        report = dict(before_file=str(before),after_file=str(after))
        for label,path in [('before',before),('after',after)]:
            prefix = args.output.with_name(args.output.name+'_'+label)
            report[label] = replay(name,route,cfg['normal_speed_kmh'],prefix,detections=path)
            report[label+'_trace'] = trace_summary(prefix.with_name(prefix.name+'_'+name+'.jsonl'))
        traces = [rows(args.output.with_name(args.output.name+'_'+label+'_'+name+'.jsonl'))
                  for label in ('before','after')]
        report['new_emergency_stamps'] = [b['stamp'] for a,b in zip(*traces) if b['emergency'] and not a['emergency']]
        report['removed_emergency_stamps'] = [a['stamp'] for a,b in zip(*traces) if a['emergency'] and not b['emergency']]
        report['input_comparison'] = compare_inputs(rows(before),rows(after),rows(folder/'groundtruth.jsonl'))
        result['results'][name] = report
    result['hashes'] = {str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({name:{label:{k:v for k,v in r[label].items() if k not in ('episodes',)}
                                  for label in ('before','after')} for name,r in result['results'].items()},indent=2))


if __name__ == '__main__':
    main()
