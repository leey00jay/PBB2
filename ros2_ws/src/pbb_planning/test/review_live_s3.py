"""실행 로그 읽기 전용 검수. 실제 소비 인지 ID를 쓰고 반올림 telemetry 자세로 근사 재구성."""
import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

from review_v3 import ROOT,Planner,Pose,load_route,recorded_message,nearest_truth
from pbb_planning.traffic import Box,boxes,urgent,clear,find_space


def read(path):
    result=[]
    for line in path.open():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:break
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--planner-source',type=Path)
    args=p.parse_args()
    plans=read(args.run/'planning.jsonl');perceptions=read(args.run/'perception.jsonl');truths=read(args.run/'groundtruth.jsonl')
    telemetry=list(csv.DictReader((args.run/'telemetry.csv').open()))
    actual_times={round(r['stamp'],3):r['stamp'] for r in plans+perceptions}
    time_offset=perceptions[0]['stamp']-round(perceptions[0]['stamp'],3)
    poses=[Pose(actual_times.get(float(t['sim_time']),float(t['sim_time'])+time_offset),float(t['x']),float(t['y']),float(t['yaw']),float(t['speed_mps'])) for t in telemetry]
    by_id={r['sequence_id']:r for r in perceptions}
    truth_times=[r['stamp'] for r in truths]
    cfg=json.loads((ROOT/'config/planning.json').read_text());route=load_route(ROOT/'config',cfg['xodr'])
    planner_class=Planner
    if args.planner_source:
        spec=importlib.util.spec_from_file_location('pbb_planning.reviewed_planner',args.planner_source)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        planner_class=module.Planner
    planner=planner_class(route,cfg['normal_speed_kmh'])
    records=[];i=0;counts=Counter();disagreements=[]
    for plan in plans:
        now=plan['stamp']
        while i<len(poses) and poses[i].stamp<=now+1e-7:
            planner.on_pose(poses[i]);i+=1
        row=by_id.get(plan['source_perception_id'])
        if row is not None:planner.on_perception(recorded_message(row))
        replay=planner.step(now)
        if replay.reason!=plan['reason']:disagreements.append(dict(stamp=now,actual=plan['reason'],replay=replay.reason))
        if row is None or plan['s'] is None or not hasattr(planner,'pose'):continue
        msg=recorded_message(row);arr=boxes(msg.obstacles,planner.history,route,plan['s'],now)
        if arr is None:continue
        # 실제 로그의 s로 점유 판단. 자세/속도는 반올림된 telemetry를 재구성한 값.
        speed=max(planner.pose.speed,planner.brake_speed)
        hits=urgent(arr,plan['s'],planner.d,speed,planner.shift,route,planner.scans,
                    getattr(planner,'stable_edges',()))
        raw_by_id={o['track_id']:o for o in row['obstacles']['obstacles']}
        truth=truths[max(0,bisect_right(truth_times,now+.0001)-1)]
        obs_pose=planner.history.at(row['obstacles']['stamp'])
        relevant=hits if plan['emergency_stop'] else []
        blocked=[b for b in arr if planner.shift and planner.goal and not clear([b],planner.shift,plan['s'],planner.goal)] if plan['reason']=='SHOULDER_BLOCKED' else []
        record=dict(stamp=now,s=plan['s'],reconstructed_s=planner.s,speed_mps=planner.pose.speed,
                    logged_reason=plan['reason'],replayed_reason=replay.reason,source_perception_id=plan['source_perception_id'],
                    observation_stamp=row['obstacles']['stamp'],brake_speed=planner.brake_speed,
                    reconstructed_shift=asdict(planner.shift) if planner.shift else None,reconstructed_goal=planner.goal,
                    direct_hits=[],blocking_boxes=[])
        if plan['reason'] in ('ONCOMING_YIELD','ONCOMING_AVOID','SHOULDER_BLOCKED'):
            truth_boxes=[]
            for actor in truth['actors']:
                u,d=route.project(actor['x'],actor['y'],plan['s'],110.,110.)
                tx,ty=route.tangent[route.index(u)];angle=actor['yaw']-math.atan2(ty,tx)
                c,a=abs(math.cos(angle)),abs(math.sin(angle));length,width=actor['size_m'][:2]
                truth_boxes.append(Box(actor['id'],1,u,d,.5*(c*length+a*width),.5*(a*length+c*width),
                                       tx*actor['vx']+ty*actor['vy'],ty*actor['vx']-tx*actor['vy']))
            record['observed_oncoming']=[dict(box=asdict(b),raw=raw_by_id[b.track],
                                             nearest_truth=nearest_truth(raw_by_id[b.track],obs_pose,truth,route))
                                         for b in arr if b.oncoming(plan['s'])]
            record['existing_path_clear_against_truth']=clear(truth_boxes,planner.shift,plan['s'],planner.goal) if planner.shift else None
            if plan['reason']=='SHOULDER_BLOCKED':
                alternative=find_space(route,arr,plan['s'],True,planner.pose.speed)
                record['alternative']=dict(shift=asdict(alternative[0]),goal=alternative[1],
                                          observed_clear=clear(arr,alternative[0],plan['s'],alternative[0].back+alternative[0].back_length),
                                          truth_clear=clear(truth_boxes,alternative[0],plan['s'],alternative[0].back+alternative[0].back_length)) if alternative else None
        for label,objects in [('direct_hits',relevant),('blocking_boxes',blocked)]:
            for b in objects:
                raw=raw_by_id[b.track]
                record[label].append(dict(box=asdict(b),raw=raw,nearest_truth=nearest_truth(raw,obs_pose,truth,route),
                                          gap_m=b.s-plan['s']-2.5-b.half_length,
                                          stopping_m=.25*speed+speed**2/10+2))
        if plan['emergency_stop']:record['phase']='direct_hazard' if hits else 'clearance_hold_or_reconstruction_mismatch'
        counts[plan['reason']]+=1;records.append(record)
    args.output.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    transitions=[];previous=None
    for r in records:
        if r['logged_reason']!=previous:
            transitions.append(r);previous=r['logged_reason']
    summary=dict(run=str(args.run),planner_source=str(args.planner_source) if args.planner_source else 'current',
                 planner_source_sha256=hashlib.sha256((args.planner_source or ROOT/'ros2_ws/src/pbb_planning/pbb_planning/planner.py').read_bytes()).hexdigest(),
                 reconstruction_uses_rounded_telemetry=True,counts=dict(counts),
                 source_plan_count=len(plans),source_last_plan_stamp=plans[-1]['stamp'],disagreements=disagreements,
                 transitions=transitions,
                 max_s_reconstruction_error_m=max(abs(r['s']-r['reconstructed_s']) for r in records),
                 hashes={str((args.run/f).resolve().relative_to(ROOT)):hashlib.sha256((args.run/f).read_bytes()).hexdigest()
                         for f in ('planning.jsonl','perception.jsonl','telemetry.csv','groundtruth.jsonl','events.jsonl')})
    args.output.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(counts=dict(counts),source_plan_count=len(plans),reason_disagreements=len(disagreements),max_s_error=summary['max_s_reconstruction_error_m']),indent=2))


if __name__=='__main__':main()
