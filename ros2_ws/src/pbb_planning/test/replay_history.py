"""과거 주행의 자기 위치와 촬영 시각을 고정하고 새 판단만 오프라인으로 비교."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

from pbb_planning.planner import Planner, Pose
from pbb_planning.route import Route
from samples import header, obstacle, perception

ROOT = Path(__file__).resolve().parents[4]


def reference(folder):
    points = json.loads((folder/'route.json').read_text())['points']
    return Route([(p['x'], p['y'], 0.) for p in points])


def poses(folder):
    with (folder/'ground_truth/vehicle_states.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            m = row['T_map_from_base_link']
            yield Pose(row['timestamp'], m[0][3], m[1][3], math.atan2(m[1][0], m[0][0]),
                       math.hypot(*row['velocity_map_mps'][:2]))


def moving(folder):
    planner = Planner(reference(folder), 30)
    frames = (folder/'front_camera/frames.jsonl').open()
    exposures = [json.loads(line)['timestamp'] for line in frames]
    frames.close()
    index = 0
    counts = Counter()
    brake = []
    start = None
    for p in poses(folder):
        if start is None:
            start = p.stamp
        t = p.stamp-start
        planner.on_pose(p)
        while index+1 < len(exposures) and exposures[index+1] <= p.stamp-.15:
            index += 1
        # 이 녹화에는 라이다가 없어 진행 방향에 합성 보행자를 0.5초간 둔다.
        objects = [obstacle(4., kind=2)] if 5. <= t < 5.5 else []
        msg = perception(p.stamp, objects, image_time=exposures[index],
                         confidence=.2 if 10. <= t < 11. else .8)
        planner.on_perception(msg)
        plan = planner.step(p.stamp)
        counts[plan.reason] += 1
        if plan.emergency:
            brake.append(t)
        if objects:
            assert plan.horn and plan.emergency
        if 10. <= t < 11.:
            assert plan.source == 'map' and plan.reason == 'FOLLOW'
    assert len(brake) == 40 and counts['FOLLOW'] > 1000
    print(folder.name, sum(counts.values()), dict(counts), 'brake', round(brake[0], 3),
          round(brake[-1], 3))


def old_lane(folder):
    route = reference(folder)
    planner = Planner(route, 30)
    counts = Counter()
    max_gap = 0.
    with (folder/'telemetry.csv').open() as f, (folder/'perception.jsonl').open() as g:
        rows = csv.DictReader(f)
        yaw = math.atan2(*route.tangent[0][::-1])
        pose = None
        for line in g:
            data = json.loads(line)
            t = data['assembly_timestamp_sim_s']
            while pose is None or pose.stamp < t-1e-6:
                row = next(rows, None)
                if row is None:
                    break
                pose = Pose(float(row['sim_time']), float(row['carla_x_m']),
                            -float(row['carla_y_m']), yaw, float(row['speed_mps']))
                planner.on_pose(pose)
            if pose.stamp < t-1e-6:
                break
            msg = perception(t)
            msg.lane = NS(header=header(data['sensor_timestamp_sim_s'], data['frame_id']),
                          source=data['lane_source'], valid=data['valid'],
                          confidence=data['confidence'],
                          centerline=[NS(x=x, y=y) for x, y in data['centerline_m']])
            planner.on_perception(msg)
            plan = planner.step(t)
            counts[plan.reason, plan.source] += 1
            assert plan.speed > 0.
            max_gap = max(max_gap, math.dist(plan.path[0][:2], (pose.x, pose.y)))
    print(folder.name, sum(counts.values()), dict(counts), 'max_gap', round(max_gap, 4))
    assert max_gap <= 1.


if __name__ == '__main__':
    for name in ('capture_day', 'capture_rain_night'):
        moving(ROOT/'data'/name)
    old_lane(ROOT.parent/'pp/runs/live_s1_20261215_193124_792412')
