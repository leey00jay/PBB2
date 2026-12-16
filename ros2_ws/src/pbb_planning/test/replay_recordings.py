"""world 녹화의 자차 궤적과 라이다 표면점으로 좌표·시각을 확인한다."""
import json
import math
from pathlib import Path

import numpy as np

from pbb_planning.hdmap import load_route
from pbb_planning.planner import Planner, Pose
from pbb_planning.traffic import boxes
from samples import obstacle, perception

ROOT = Path(__file__).resolve().parents[4]


def records(path):
    # 녹화 중인 파일은 마지막 줄이 쓰이는 도중일 수 있다.
    with path.open() as f:
        for line in f:
            if line.endswith('\n'):
                yield json.loads(line)


def reference(route, row, point):
    # 쿼터니언으로 센서 점을 옮기고 경로 전체 선분에서 독립적으로 최근접점 계산
    _, _, z, w = row['q']
    yaw = 2*math.atan2(z, w)
    c, a = math.cos(yaw), math.sin(yaw)
    x, y = map(float, point[:2])
    target = np.array([row['x']+c*x-a*y, row['y']+a*x+c*y])
    delta = np.diff(route.xy, axis=0)
    f = np.clip(np.sum((target-route.xy[:-1])*delta, axis=1)/route.ds**2, 0., 1.)
    err = target-route.xy[:-1]-delta*f[:, None]
    i = np.argmin(np.sum(err**2, axis=1))
    right = (delta[i, 1], -delta[i, 0])
    return route.s[i]+route.ds[i]*f[i], np.dot(right, err[i])/route.ds[i]


def replay(route, directory):
    planner = Planner(route, 30, map_only=True)
    rows = list(records(directory/'odometry.jsonl'))
    scans = {scan['frame']: scan for scan in records(directory/'lidar.jsonl')}
    if not rows or not scans:
        print(directory.name, '완성된 위치·라이다 쌍 없음')
        return
    start_error, s_error, ds, dd = [], [], [], []
    sampled = 0
    delays = []
    for i, row in enumerate(rows):
        t = row['stamp']
        pose = Pose(t, row['x'], row['y'], row['yaw'], math.hypot(row['vx'], row['vy']))
        planner.on_pose(pose)
        plan = planner.step(t)
        start_error.append(math.dist(plan.path[0][:2], (pose.x, pose.y)))
        s_error.append(abs(planner.s-row['route_s']))
        if i < 3 or i % 5:
            continue
        old = rows[i-3]
        scan = scans.get(old['frame'])
        if not scan:
            continue
        cloud = np.load(directory/scan['file'], allow_pickle=False)
        assert cloud.shape == (scan['points'], 4)
        sampled += 1
        delays.append(t-scan["stamp"])
        # 전방 좌우에서 각각 가장 가까운 반사점. 크기와 속도는 합성 고정값.
        x, y, z = cloud[:, :3].T
        for side in (-1, 1):
            hits = cloud[(x > 4.) & (x < 20.) & (side*y > 0.) & (side*y < 5.)
                         & (z > .3) & (z < 2.)]
            if not len(hits):
                continue
            point = hits[hits[:, 0].argmin()]
            item = obstacle(float(point[0]), float(point[1]), kind=4, valid=False)
            array = perception(scan['stamp'], [item]).obstacles
            b, = boxes(array, planner.history, route, planner.s, t)
            rs, rd = reference(route, old, point)
            if 0 < rs < route.length:
                ds.append(abs(b.s-rs))
                dd.append(abs(b.d-rd))
    print(directory.name, 'poses', len(rows), 's_end', rows[-1]['route_s'],
          'max_s_error', round(max(s_error), 4), 'max_start', round(max(start_error), 4),
          'scans', sampled, 'delay_s', (round(min(delays), 3), round(max(delays), 3)),
          'returns', len(ds), 'max_ds', round(max(ds, default=0.), 5),
          'max_dd', round(max(dd, default=0.), 5))
    assert max(s_error) < .1 and max(start_error) <= 1.
    assert ds and max(ds) < .1 and max(dd) < .1


if __name__ == '__main__':
    config = ROOT/'config'
    route = load_route(config, json.loads((config/'planning.json').read_text())['xodr'])
    for directory in sorted((ROOT/'data/recordings').glob('rec_*')):
        replay(route, directory)
