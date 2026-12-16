from pbb_perception.road import Road
"""차선 처리를 제외한 라이다·신호 개별 시간 측정."""
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from pbb_perception.replay import rows,pose_of
from pbb_perception.lidar import Tracker
from pbb_perception.lights import Lights,unknown
from evaluate import evaluate,metrics


def run(folder,out):
    cv2.setNumThreads(1)
    det = Lights(Path.cwd(),json.loads(Path('config/perception.json').read_text())['camera'])
    tracker = Tracker(Road())
    poses = {r['frame']:pose_of(r) for r in rows(folder,'odometry')}
    frames = {r['frame']:r for r in rows(folder,'front')}
    times = []
    missing = 0
    with out.open('w') as stream:
        for row in rows(folder,'lidar'):
            fid,t = row['frame'],row['stamp']
            if fid not in poses:
                missing += 1
                continue
            cloud = np.load(folder/row['file'],allow_pickle=False)
            before = time.perf_counter()
            objects = tracker.detect(cloud,t,poses[fid])
            elapsed = (time.perf_counter()-before)*1000
            light = unknown(t)
            if fid in frames:
                im = cv2.imread(str(folder/frames[fid]['file']))
                before = time.perf_counter()
                light = det.detect(im,t,poses[fid])
                times.append((time.perf_counter()-before)*1000)
            print(json.dumps(dict(traffic_light=light,lidar_ms=elapsed,
                                  obstacles=dict(stamp=t,obstacles=objects))),file=stream)
    print('missing_pose',missing,'light_ms',metrics(times))
    evaluate(folder,out)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
