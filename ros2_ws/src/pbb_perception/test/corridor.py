"""경로 회랑 내 정답 매칭. 뒷구간도 같은 폭으로 별도 집계."""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from pbb_perception.replay import rows,pose_of
from pbb_perception.lidar import rotation
from evaluate import matches

route = json.loads(Path('config/route.json').read_text())['points']
xy = np.array([[p['x'],p['y']] for p in route])
yaw = np.array([p['yaw'] for p in route])
s = np.array([p['s'] for p in route])
tree = cKDTree(xy)


def project(points):
    _,i = tree.query(points)
    dx,dy = (points-xy[i]).T
    c,b = np.cos(yaw[i]),np.sin(yaw[i])
    return s[i]+dx*c+dy*b,dy*c-dx*b


def check(folder,output,verbose=False):
    odom = {r['stamp']:r for r in rows(folder,'odometry')}
    gt = {r['stamp']:r for r in rows(folder,'groundtruth')}
    totals,hits,classes,false = Counter(),Counter(),Counter(),Counter()
    times,errors = [],[]
    frames = fast = large = 0
    near = Counter()
    unmatched = Counter()
    with open(output) as f:
        for result in map(json.loads,f):
            scan = result['obstacles']
            t = scan['stamp']
            pose = pose_of(odom[t])
            rot = rotation(pose[3])
            times.append(result['lidar_ms'])
            obs = scan['obstacles']
            actors = gt[t]['actors']
            truth = [dict(center=[a['base_x'],a['base_y']],classification=a['class'],role=a['role'],
                          velocity_mps=np.array([a['vx'],a['vy']])@rot) for a in actors]
            for obj in obs:
                fast += obj['velocity_valid'] and abs(obj['velocity_mps'][1])>15
                large += max(obj['size_m'])>12
            all_items = truth+obs
            positions = np.array([o['center'][:2] for o in all_items])@rot.T+pose[:2]
            station,offset = project(positions)
            along = station-odom[t]['route_s']
            for item,u,d in zip(all_items,along,offset):
                item['u'],item['d'] = u,d
                item['region'] = ('front' if 0<=u<=50 else 'rear' if -100<=u<0 else '') if abs(d)<=3 else ''
            for a in truth:
                if a['region']:
                    totals[a['region'],a['role']]+=1
                    if a['role']=='pedestrian' and 0<=a['u']<=25:
                        near['truth']+=1
            for a,p,_ in matches(truth,obs):
                p['matched'] = True
                if a['region']:
                    key = a['region'],a['role']
                    hits[key]+=1
                    if a['role']=='pedestrian' and 0<=a['u']<=25:
                        near['hit']+=1
                        near['pedestrian']+=p['classification']=='PEDESTRIAN'
                    classes[key]+=a['classification']==p['classification']
                    if p['velocity_valid']:
                        errors.append(np.linalg.norm(p['velocity_mps'][:2]-a['velocity_mps']))
            bad = [o for o in obs if o['region']=='front' and not o.get('matched')]
            frames += bool(bad)
            if bad:
                unmatched['within1.5' if min(abs(o['d']) for o in bad)<1.5 else 'outer']+=1
            for o in bad:
                false[o['classification']]+=1
                if verbose:
                    print(gt[t]['frame'],round(o['u'],1),round(o['d'],1),o['classification'],
                          np.round(o['center'],1),np.round(o['size_m'],1),o['confidence'])
    print('near_ped',near,'unmatched',unmatched)
    print('false',frames,len(times),false,'speed',len(errors),np.percentile(errors,[50,95]) if errors else [],
          'fast,large',fast,large,'ms',np.mean(times),max(times))
    for key,n in totals.items():
        print(key,n,hits[key],classes[key])


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)
