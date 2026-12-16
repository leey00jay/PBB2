"""저장한 결과만 정답과 비교한다. 인지 노드에서 import하지 않는다."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from pbb_perception.lidar import rotation
from pbb_perception.replay import rows, pose_of


def matches(truth, predictions):
    if not truth or not predictions:
        return
    distances = cdist([a['center'][:2] for a in truth],
                      [p['center'][:2] for p in predictions])
    gates = np.array([1. if a['classification']=='PEDESTRIAN' else 2.5 for a in truth])
    costs = np.where(distances<=gates[:,None],distances,1e6)
    for i,j in zip(*linear_sum_assignment(costs)):
        if costs[i,j]<1e6:
            yield truth[i],predictions[j],distances[i,j]


def actors(row,pose):
    rot = rotation(pose[3])
    for a in row['actors']:
        center = (np.array([a['x'],a['y']])-pose[:2]) @ rot
        if np.linalg.norm(center)>50:
            continue
        kind = a['type']
        label = 'PEDESTRIAN' if kind.startswith(('walker','pedestrian')) else 'VEHICLE'
        yield dict(center=center,classification=label,
                   velocity_mps=np.array([a['vx'],a['vy']]) @ rot)


def metrics(values):
    if values:
        return dict(n=len(values),mean=float(np.mean(values)),max=float(max(values)))


def evaluate(folder,output):
    odom = {round(r['stamp'],6):pose_of(r) for r in rows(folder,'odometry')}
    gt = {round(r['stamp'],6):r for r in rows(folder,'groundtruth')}
    times,positions,velocity = [],[],[]
    signals,classes,totals = Counter(),Counter(),Counter()
    evaluated = set()
    with output.open() as f:
        for result in map(json.loads,f):
            scan = result['obstacles']
            t = round(scan['stamp'],6)
            times.append(result['lidar_ms'])
            truth = list(actors(gt[t],odom[t]))
            totals.update(a['classification'] for a in truth)
            for a,p,distance in matches(truth,scan['obstacles']):
                classes[a['classification'],p['classification']] += 1
                positions.append(distance)
                if p['velocity_valid']:
                    velocity.append(np.linalg.norm(p['velocity_mps'][:2]-a['velocity_mps']))
            light = result.get('camera_light',result.get('traffic_light'))
            if light is None:
                continue
            cam = round(light['stamp'],6)
            if light['relevant_to_ego'] and cam not in evaluated:
                evaluated.add(cam)
                states = {str(l['opendrive_id']):l['state'].upper() for l in gt[cam]['traffic_lights']}
                signals[states[light['signal_id']],light['state']] += 1
    print(folder.name,totals,classes)
    print('position_m',metrics(positions),'velocity_mps',metrics(velocity),'lidar_ms',metrics(times))
    print('signals',signals,'red_green',signals['RED','GREEN']+signals['GREEN','RED'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    evaluate(args.folder,args.output)
