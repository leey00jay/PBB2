"""저장된 인지 상자와 같은 녹화의 자차 위치를 맞춰서 판단만 재생한다."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

from pbb_planning.hdmap import load_route
from pbb_planning.planner import Planner, Pose
from samples import obstacle, perception

ROOT = Path(__file__).resolve().parents[4]
KINDS = ('UNKNOWN', 'VEHICLE', 'PEDESTRIAN', 'CYCLIST', 'STATIC')


def detection(data):
    x, y, _ = data['center']
    vx, vy, _ = data['velocity_mps']
    b = obstacle(x, y, vx, vy, KINDS.index(data['classification']),
                 data['track_id'], data['velocity_valid'])
    b.pose.orientation.z = math.sin(data['yaw']/2)
    b.pose.orientation.w = math.cos(data['yaw']/2)
    b.size_m.x, b.size_m.y, _ = data['size_m']
    return b


def replay(folder, detections):
    config = ROOT/'config'
    planner = Planner(load_route(config, json.loads((config/'planning.json').read_text())['xodr']), 30)
    with (folder/'odometry.jsonl').open() as f:
        poses = {row['stamp']: row for row in map(json.loads, f)}
    previous = None
    counts = Counter()
    costs = []
    with detections.open() as f:
        for row in map(json.loads, f):
            scan = row['obstacles']
            t = scan['stamp']
            pose = poses[t]
            planner.on_pose(Pose(t, pose['x'], pose['y'], pose['yaw'],
                                 math.hypot(pose['vx'], pose['vy'])))
            light = row['traffic_light']
            msg = perception(t, [detection(obj) for obj in scan['obstacles']],
                             color=('UNKNOWN', 'RED', 'YELLOW', 'GREEN').index(light['state']),
                             light_id=light['signal_id'], image_time=light['stamp'])
            msg.obstacles.valid = scan.get('valid', True)
            msg.traffic_light.valid = light['valid']
            msg.traffic_light.relevant_to_ego = light['relevant_to_ego']
            msg.traffic_light.source = light['source']
            # 간략 기록에는 차선·상태가 없어 지도 경로와 정상 센서 상태로 시험
            msg.lane.valid = False
            if 'sensors' in row:
                msg.sensors = [NS(sensor_name=s['sensor_name'],
                                  status=('UNKNOWN', 'OK', 'STALE', 'FAILED').index(s['status']))
                               for s in row['sensors']]
            planner.on_perception(msg)
            start = time.perf_counter()
            result = planner.step(t)
            costs.append((time.perf_counter()-start)*1000)
            counts[result.reason] += 1
            if result.reason != previous:
                print(round(t, 2), 's', round(planner.s, 1), result.reason)
                previous = result.reason
    print(folder.name, 'steps', len(costs), 'ms median/p95/max',
          np.round(np.percentile(costs, [50, 95, 100]), 2), dict(counts))


if __name__ == '__main__':
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
