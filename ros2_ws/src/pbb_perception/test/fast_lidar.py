import json
import time
import sys
from pathlib import Path
import numpy as np
import cv2
from pbb_perception.replay import rows,pose_of
from pbb_perception.road import Road
from pbb_perception.lidar import Tracker
from corridor import check


def run(folder,output):
    cv2.setNumThreads(1)
    tracker = Tracker(Road())
    odom = {r['frame']:pose_of(r) for r in rows(folder,'odometry')}
    with output.open('w') as f:
        for row in rows(folder,'lidar'):
            cloud = np.load(folder/row['file'])
            t = time.perf_counter()
            obs = tracker.detect(cloud,row['stamp'],odom[row['frame']])
            elapsed = (time.perf_counter()-t)*1000
            print(json.dumps(dict(obstacles=dict(stamp=row['stamp'],obstacles=obs),
                                  lidar_ms=elapsed)),file=f)
    check(folder,output)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
