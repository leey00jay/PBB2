"""원시 녹화의 파일·시각·형식과 기록 완료 여부를 독립 검사한다.

네트워크/노드를 사용하지 않는다. 내용 검사는 자율주행 성공 판정이 아니다.
새 --record-sensors 자료에는 --strict를 써서 정상 종료·누락 없는 기록도 요구한다.
"""
import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path

import cv2
import numpy as np

STREAMS = ('front', 'rear', 'lidar', 'odometry', 'imu', 'v2x')
REQUIRED = ('front', 'lidar', 'odometry', 'imu')


def inspect(folder, sample_images=3, strict=False):
    folder = Path(folder).resolve()
    errors, warnings, streams, times = [], [], {}, {}
    def read(path):
        try:
            return json.loads(path.read_text())
        except (ValueError, OSError) as exc:
            errors.append(f'{path.name}: {type(exc).__name__}')
            return {}
    meta = read(folder/'meta.json')
    if not isinstance(meta, dict):
        errors.append('meta.json: object required')
        meta = {}
    for name in STREAMS:
        path = folder/(name+'.jsonl')
        if not path.exists():
            (errors if name in REQUIRED or strict else warnings).append(name+': stream missing')
            streams[name] = {'rows': 0, 'missing': True}
            times[name] = []
            continue
        rows, seen, previous = [], set(), {}
        for index, line in enumerate(path.read_text().splitlines(), 1):
            try:
                row = json.loads(line)
                stamp = float(row['stamp'])
                if not math.isfinite(stamp):
                    raise ValueError('nonfinite stamp')
                key = str(row['signal_id']) if name == 'v2x' else name
                if key in previous and stamp <= previous[key]:
                    raise ValueError('nonincreasing sample time')
                previous[key] = stamp
                if name in ('front', 'rear', 'lidar'):
                    target = (folder/row['file']).resolve()
                    if not target.is_relative_to(folder) or not target.is_file():
                        raise ValueError('missing file or file outside recording')
                    if target in seen:
                        raise ValueError('sample file reused')
                    seen.add(target)
                    if name == 'lidar':
                        points = np.load(target, allow_pickle=False, mmap_mode='r')
                        if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
                            raise ValueError('expected float32 N x 4 lidar')
                        if not np.isfinite(points).all() or row.get('points', len(points)) != len(points):
                            raise ValueError('lidar points count/nonfinite')
                if name == 'odometry':
                    values = [row[k] for k in ('x','y','z','yaw','vx','vy','vz','wz')] + list(row['q'])
                    if len(row['q']) != 4 or not all(math.isfinite(v) for v in values):
                        raise ValueError('invalid odometry')
                    if abs(sum(v*v for v in row['q'])-1) > .005:
                        raise ValueError('non-unit quaternion')
                if name == 'imu':
                    if len(row['accel']) != 3 or len(row['gyro']) != 3:
                        raise ValueError('invalid IMU vectors')
                    if not all(math.isfinite(v) for v in row['accel']+row['gyro']):
                        raise ValueError('nonfinite IMU')
                if name == 'v2x' and row['state'] not in ('RED','YELLOW','GREEN','UNKNOWN'):
                    raise ValueError('unknown signal enum')
                rows.append(row)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                errors.append(f'{name}:{index}: {exc}')
        times[name] = [r['stamp'] for r in rows]
        metrics = {'rows': len(rows), 'files_checked': len(seen)}
        if not rows:
            (errors if name in REQUIRED or strict else warnings).append(name+': empty stream')
        elif name != 'v2x':
            gaps = np.diff(times[name])
            metrics.update(first_stamp=times[name][0], last_stamp=times[name][-1],
                           max_gap_s=float(gaps.max()) if len(gaps) else None)
            rate = meta.get('sensors',{}).get({'front':'front_camera','rear':'rear_camera'}.get(name,name),{})
            hz = rate.get('fps',rate.get('rate_hz',rate.get('rotation_hz')))
            if hz and len(gaps):
                metrics['gaps_above_1_5_periods'] = int(np.sum(gaps>1.5/hz))
                if metrics['gaps_above_1_5_periods']:
                    warnings.append(name+': sampling gaps present')
        if rows and name in ('front','rear'):
            indexes = np.unique(np.linspace(0,len(rows)-1,min(sample_images,len(rows)),dtype=int))
            cfg = meta.get('sensors',{}).get(name+'_camera',{})
            for i in indexes:
                image = cv2.imread(str(folder/rows[i]['file']))
                if image is None or image.shape != (cfg.get('height'),cfg.get('width'),3):
                    errors.append(f'{name}:{int(i)+1}: image decode/shape mismatch')
            metrics['images_decoded'] = len(indexes)
            metrics['image_decode_scope'] = 'all' if len(indexes)==len(rows) else 'evenly spaced sample'
        streams[name] = metrics
    poses, scans = times.get('odometry',[]), times.get('lidar',[])
    outside = sum(not poses or t<poses[0]-1e-7 or t>poses[-1]+1e-7 for t in scans)
    if outside:
        errors.append(f'{outside} lidar samples outside odometry time coverage')
    max_bracket = 0.
    for t in scans:
        i = bisect_left(poses,t)
        if 0<i<len(poses) and abs(poses[i]-t)>1e-7:
            max_bracket = max(max_bracket,poses[i]-poses[i-1])
    route = folder/meta.get('route_file','route.json')
    if not route.is_file():
        (errors if strict else warnings).append('route snapshot missing; legacy external reference is not verified')
    status_path = folder/'recording_status.json'
    completion = False
    if status_path.exists():
        status = read(status_path)
        bad = []
        if not isinstance(status,dict):
            status = {}
            bad.append('recording status is not an object')
        if meta.get('status') != 'CLOSED': bad.append('meta is not CLOSED')
        for key, expected in (('worker_alive',False),('pending',0),('close_timeout',False)):
            if key not in status or status[key] != expected: bad.append(key)
        if status.get('complete_for_published_samples') is not True:
            bad.append('published samples incomplete')
        if status.get('sensor_workers_stopped') is not True:
            bad.append('sensor workers not confirmed stopped')
        counts = status.get('counts',{})
        if not isinstance(counts,dict): counts = {}
        for name in STREAMS:
            c = counts.get(name,{})
            if not isinstance(c,dict): c = {}
            if any(c.get(k,0) for k in ('dropped_full','dropped_closed','dropped_shutdown','write_errors','out_of_order')):
                bad.append(name+': drops/errors')
            if not c or c.get('received') != c.get('enqueued') or c.get('enqueued') != c.get('written'):
                bad.append(name+': count mismatch')
            if c.get('written') != streams[name]['rows']:
                bad.append(name+': manifest line count mismatch')
        upstream = meta.get('sensor_status',{})
        if not isinstance(upstream,dict) or not upstream:
            bad.append('upstream sensor completion evidence missing')
            upstream = {}
        for name in ('front','rear','lidar','imu'):
            if not isinstance(upstream.get(name),dict) or upstream[name].get('worker_alive') is not False:
                bad.append(name+': upstream worker stop evidence missing')
        for name, c in upstream.items():
            if not isinstance(c,dict) or c.get('dropped') or c.get('error') or c.get('worker_alive'):
                bad.append(name+': upstream sensor loss/error')
        completion = not bad
        (errors if strict else warnings).extend(bad)
    else:
        (errors if strict else warnings).append('recording completion evidence missing (legacy or still running)')
    return {'recording':str(folder), 'strict':strict, 'content_valid':not errors,
            'completion_verified':completion, 'autonomy_pass':False,
            'streams':streams, 'lidar_outside_odom':outside, 'max_odom_interpolation_bracket_s':max_bracket,
            'errors':errors, 'warnings':warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--sample-images',type=int,default=3)
    args = parser.parse_args()
    if args.sample_images<1: parser.error('--sample-images must be positive')
    result = inspect(args.recording,args.sample_images,args.strict)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f: json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if result['content_valid'] and (not args.strict or result['completion_verified']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
