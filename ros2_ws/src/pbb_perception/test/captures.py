import json
import time
from pathlib import Path
import cv2
import numpy as np
from pbb_perception.lane import LaneDetector

root = Path(__file__).resolve().parents[4]
cv2.setNumThreads(1)


def images(folder):
    for row in (folder/'front_camera/frames.jsonl').read_text().splitlines():
        r = json.loads(row)
        yield r, cv2.imread(str(folder/'front_camera'/r['file']))


def lanes(folder):
    det = LaneDetector(root, json.loads((root/'config/perception.json').read_text())['camera'])
    states = [json.loads(s) for s in (folder/'ground_truth/vehicle_states.jsonl').read_text().splitlines()]
    poses = np.array([s['T_map_from_base_link'] for s in states])
    yaw = np.unwrap(np.arctan2(poses[:,1,0], poses[:,0,0]))
    straight = {s['frame'] for i,s in enumerate(states[:-10])
                if np.ptp(yaw[i:i+11]) < np.deg2rad(1)
                and np.linalg.norm(poses[i+10,:2,3]-poses[i,:2,3]) > 3}
    times, offsets = [], []
    valid = 0
    for r, image in images(folder):
        t = time.perf_counter()
        lane = det.detect(image, r['timestamp'])
        times.append((time.perf_counter()-t)*1000)
        if lane['valid']:
            valid += 1
            x,y = np.array(lane['centerline']).T
            if r['frame'] in straight and x[0] <= 8 <= x[-1]:
                offsets.append(np.interp(8,x,y))
    print(folder.name, valid, len(times), np.mean(times), max(times),
          len(straight), len(offsets), np.percentile(offsets,[5,50,95]) if offsets else None)


if __name__ == '__main__':
    for folder in sorted((root/'data').glob('capture_*')):
        lanes(folder)
