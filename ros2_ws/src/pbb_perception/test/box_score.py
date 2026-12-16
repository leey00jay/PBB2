"""차량 중심뿐 아니라 OBB 점유영역과 정지 물체의 가짜 횡속도를 평가한다."""
import argparse
import json
from pathlib import Path
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree

from evaluate import matches
from pbb_perception.lidar import rotation
from pbb_perception.replay import rows, pose_of


def rectangle(xy, size, yaw):
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    return (corners*np.asarray(size[:2]) @ rotation(yaw).T+xy).astype(np.float32)


def iou(a, b):
    overlap, _ = cv2.intersectConvexConvex(a, b)
    return float(overlap/(cv2.contourArea(a)+cv2.contourArea(b)-overlap))


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)),
                p50=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(max(values))) if values else dict(n=0)


def score(folder, output):
    route = json.loads(Path('config/route.json').read_text())['points']
    route_xy = np.array([[p['x'], p['y']] for p in route])
    route_s = np.array([p['s'] for p in route])
    route_yaw = np.array([p['yaw'] for p in route])
    tree = cKDTree(route_xy)
    odom = {r['stamp']: r for r in rows(folder, 'odometry')}
    truth = {r['stamp']: r for r in rows(folder, 'groundtruth')}
    measures = []
    false_frames, false_boxes, static_velocity, static_moving = 0, 0, 0, 0
    times = []
    with output.open() as stream:
        for result in map(json.loads, stream):
            scan = result['obstacles']
            stamp = scan['stamp']
            pose = pose_of(odom[stamp])
            rot = rotation(pose[3])
            actors = [dict(a, center=[a['base_x'], a['base_y']], classification=a['class'])
                      for a in truth[stamp]['actors']]
            bad = False
            for actor, obj, center_error in matches(actors, scan['obstacles']):
                if actor['class'] != 'VEHICLE' or math.hypot(actor['base_x'], actor['base_y']) > 50:
                    continue
                true_xy = np.array([actor['x'], actor['y']])
                measured_xy = np.array(obj['center'][:2]) @ rot.T+pose[:2]
                _, near = tree.query(true_xy)
                tangent = route_yaw[near]
                path_rot = rotation(tangent)
                true_sd = (true_xy-route_xy[near]) @ path_rot
                measured_sd = (measured_xy-route_xy[near]) @ path_rot
                along = route_s[near]+true_sd[0]-odom[stamp]['route_s']
                world_yaw = obj['yaw']+pose[3]
                true_half = .5*(abs(math.sin(actor['yaw']-tangent))*actor['size_m'][0]
                               + abs(math.cos(actor['yaw']-tangent))*actor['size_m'][1])
                measured_half = .5*(abs(math.sin(world_yaw-tangent))*obj['size_m'][0]
                                   + abs(math.cos(world_yaw-tangent))*obj['size_m'][1])
                true_clearance = abs(true_sd[1])-true_half-1.2
                measured_clearance = abs(measured_sd[1])-measured_half-1.2
                static = math.hypot(actor['vx'], actor['vy']) < .1
                false = static and 0 <= along <= 50 and true_clearance > 0 and measured_clearance < 0
                bad |= false
                false_boxes += int(false)
                velocity = np.array(obj['velocity_mps'][:2]) @ rot.T @ path_rot
                if static and obj['velocity_valid']:
                    static_velocity += 1
                    static_moving += abs(velocity[1]) > .5
                measures.append(dict(stamp=stamp, actor=actor['id'], track_id=obj['track_id'],
                    role=actor['role'], along=float(along), center_error_m=float(center_error),
                    iou=iou(rectangle(true_xy, actor['size_m'], actor['yaw']),
                            rectangle(measured_xy, obj['size_m'], world_yaw)),
                    yaw_error_deg=abs(math.degrees(math.remainder(world_yaw-actor['yaw'], math.pi))),
                    true_clearance_m=float(true_clearance), measured_clearance_m=float(measured_clearance),
                    false_intrusion=bool(false), static=static,
                    velocity_valid=obj['velocity_valid'], lateral_speed_mps=float(velocity[1])))
            false_frames += int(bad)
            times.append(result['lidar_ms'])
    result = dict(output=str(output), frames=len(times), vehicle_matches_50m=len(measures),
                  center_error_m=stats([r['center_error_m'] for r in measures]),
                  iou=stats([r['iou'] for r in measures]),
                  yaw_error_deg=stats([r['yaw_error_deg'] for r in measures]),
                  false_static_intrusion_frames=false_frames, false_static_intrusion_boxes=false_boxes,
                  static_velocity_valid=static_velocity, static_lateral_speed_over_05=int(static_moving),
                  static_lateral_abs_mps=stats([abs(r['lateral_speed_mps']) for r in measures
                                                if r['static'] and r['velocity_valid']]),
                  lidar_ms=stats(times))
    return result, measures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result, measures = score(args.folder, args.output)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    args.out.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in measures))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
