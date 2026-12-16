import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .core import Perception


def rows(folder, name):
    path = folder/(name+'.jsonl')
    if path.exists():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def pose_of(row):
    p = row.get('pose',row)
    pitch = p.get('pitch',0.)
    if 'q' in p:
        x,y,z,w = p['q']
        pitch = float(np.arcsin(np.clip(2*(x*z-w*y),-1,1)))
    return [p['x'],p['y'],p.get('z',0.),p['yaw'],pitch]


def stream(folder, core):
    streams = {key:iter(rows(folder,key)) for key in ('odometry','imu','rear','front','v2x')}
    pending = {k:next(it,None) for k,it in streams.items()}
    for scan in rows(folder,'lidar'):
        stamp = scan['stamp']
        for key,it in streams.items():
            while pending[key] and pending[key]['stamp']<=stamp+1e-7:
                row = pending[key]
                t = row['stamp']
                if key=='odometry':
                    core.poses.add(t,pose_of(row))
                elif key=='v2x':
                    core.broadcast(t,str(row['signal_id']),row['state'],row.get('valid',True))
                elif key=='front':
                    image = cv2.imread(str(folder/row['file']))
                    if image is None or image.shape!=(540,960,3):
                        raise ValueError(row['file'])
                    core.front(t,image)
                else:
                    core.last['imu' if key=='imu' else 'rear_camera'] = t
                pending[key] = next(it,None)
        if pending['odometry']:
            row = pending['odometry']
            core.poses.add(row['stamp'],pose_of(row))
        yield core.process(stamp,np.load(folder/scan['file'],allow_pickle=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--project-dir',type=Path,default=Path.cwd())
    parser.add_argument('--traffic-light-source',choices=['camera','v2x','camera_v2x'])
    args = parser.parse_args()
    for name in ['odometry','lidar','front']:
        if not (args.folder/(name+'.jsonl')).exists():
            parser.error(name+'.jsonl 없음')
    core = Perception(args.project_dir,args.traffic_light_source)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('w') as out:
        for result in stream(args.folder,core):
            out.write(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
