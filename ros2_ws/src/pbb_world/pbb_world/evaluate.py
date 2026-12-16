"""실행 기록 평가 전용. 빠진 증거는 통과로 보지 않는다.

python -m pbb_world.evaluate runs/<실행 폴더> [프로젝트 경로]
"""
import csv
from bisect import bisect_left
from functools import lru_cache
import json
import math
import sys
from pathlib import Path

from .horn import HORN_SECONDS
from .redlight import EGO_SIZE, bumper_gap
from .route_geometry import RouteTracker

ZONES = ('S1', 'S2', 'S3', 'S5', 'S4')
MAX_SAMPLE_GAP = 0.075       # 20Hz 기록: 다른 틱의 오래된 정답을 대신 쓰지 않음
SAMPLE_MATCH_TOLERANCE = 0.005  # telemetry/event의 소수 3자리 반올림 차이만 허용
S2_PENDING = ('같은 조건 dry/ice 물리 실측 연결', '같은 조건 보정 끔/켬 주행 연결')


def _reject_constant(value):
    raise ValueError('유한수가 아님: ' + value)


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('유한수가 아님: ' + value)
    return number


def read_json(path, default=None, errors=None):
    try:
        return json.loads(Path(path).read_text(), parse_constant=_reject_constant, parse_float=_finite_float)
    except (OSError, ValueError) as exc:
        if errors is not None:
            errors.append(f'{Path(path).name}: {type(exc).__name__}')
        return default


def read_jsonl(path, errors=None):
    out = []
    if not Path(path).exists():
        return out
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        try:
            row = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
            if not isinstance(row, dict):
                raise ValueError('객체가 아님')
            out.append(row)
        except ValueError:
            if errors is not None:
                errors.append(f'{Path(path).name}:{i}: 잘못된 기록')
    return out


def read_rows(path, errors=None):
    if not Path(path).exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    good = []
    for i, row in enumerate(rows, 2):
        try:
            for key in ('sim_time', 'x', 'y', 'yaw', 'speed_mps', 'brake', 'route_s', 'cross_track_m', 'collisions'):
                row[key] = float(row[key])
                if not math.isfinite(row[key]):
                    raise ValueError('유한수가 아님')
            good.append(row)
        except (KeyError, ValueError, TypeError):
            if errors is not None:
                errors.append(f'telemetry.csv:{i}: 잘못된 기록')
    return good


def box_corners(x, y, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * dx * length / 2 - s * dy * width / 2,
             y + s * dx * length / 2 + c * dy * width / 2)
            for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def box_gap(p, q):
    """분리축 검사로 교차도 검사. 모서리가 안에 없어도 두 상자는 겹칠 수 있다."""
    separated = False
    for poly in (p, q):
        for a, b in zip(poly, poly[1:] + poly[:1]):
            nx, ny = -(b[1] - a[1]), b[0] - a[0]
            pp = [x * nx + y * ny for x, y in p]
            qq = [x * nx + y * ny for x, y in q]
            if max(pp) < min(qq) or max(qq) < min(pp):
                separated = True
    if not separated:
        return 0.0
    return min(_seg_dist(v, poly[i], poly[(i + 1) % 4])
               for vertices, poly in ((p, q), (q, p)) for v in vertices for i in range(4))


def first(events, name):
    return next((e for e in events if e.get('event') == name), None)


def event_control_time(event):
    """새 사건만 브리지 /clock의 나노초 변환과 control.jsonl의 초 표현을 따른다."""
    if 'stamp_raw' not in event:
        return event['stamp']
    sim = event['stamp_raw']
    if type(sim) not in (int, float) or round(sim, 3) != event['stamp']:
        raise ValueError('사건 원시각과 기록 시각 불일치')
    sec, ns = divmod(round(sim * 1e9), 1_000_000_000)
    return sec + ns * 1e-9


def nearest(records, stamp, key='stamp'):
    if isinstance(records, tuple):
        times, records = records
        i = bisect_left(times, stamp)
        valid = records[max(0, i - 1):i + 1]
    else:
        valid = [r for r in records if isinstance(r.get(key), (int, float))]
    row = min(valid, key=lambda r: abs(r[key] - stamp), default=None)
    return row if row is not None and abs(row[key] - stamp) <= SAMPLE_MATCH_TOLERANCE else None


def sensor_status(row, name):
    sensors = row.get('sensors', [])
    if isinstance(sensors, list):
        sensor = next((s for s in sensors if isinstance(s, dict) and s.get('sensor_name') == name), {})
    elif isinstance(sensors, dict):
        sensor = sensors.get(name, {})
    else:
        sensor = {}
    status = sensor.get('status') if isinstance(sensor, dict) else sensor
    return {0: 'UNKNOWN', 1: 'OK', 2: 'STALE', 3: 'FAILED'}.get(status, status)


def _healthy_before_contamination(perception, t):
    # 연출기 사건은 밀리초로 반올림된다. 인지도 같은 정밀도로 [t-0.5, t)를 비교한다.
    end_ms = round(t * 1000)
    last_stamp, last_status = -math.inf, None
    for row in perception:
        stamp = row.get('stamp')
        if not isinstance(stamp, (int, float)) or not end_ms - 500 <= round(stamp * 1000) < end_ms:
            continue
        status = sensor_status(row, 'front_camera')
        if status == 'FAILED':
            return False
        if status != 'STALE' and stamp >= last_stamp:
            last_stamp, last_status = stamp, status
    return last_status == 'OK'


def flag(row, key):
    return row.get(key) in (True, 1, '1', 'true', 'True')


def _zone_result(checks, missing=(), **metrics):
    return dict(metrics, checks=checks, evidence_missing=list(missing),
                **{'pass': bool(checks) and all(checks.values()) and not missing})


@lru_cache(maxsize=1)
def _town_map():
    from .route_build import load_map
    return load_map()  # 로컬 OpenDRIVE만 사용


def _lane_at(x, y, z):
    import carla
    loc = carla.Location(x=x, y=-y, z=z)
    road_map = _town_map()
    wp = road_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
    if wp is not None:
        return str(wp.lane_type), 'Any'
    # 도로 연결부에서 Any가 비어도 같은 점이 Driving으로 확인되는 경우가 있다.
    for kind in (carla.LaneType.Driving, carla.LaneType.Shoulder):
        wp = road_map.get_waypoint(loc, project_to_road=False, lane_type=kind)
        if wp is not None:
            return str(wp.lane_type), str(kind)
    return None, None


def shoulder_metrics(row, ready, tracker):
    """정차 차체의 보조 지표. 원점 기준 합격 판정에는 사용하지 않는다."""
    out = dict(vehicle_fully_on_shoulder=None, max_driving_lane_overlap_m=None,
               stop_heading_error_deg=None, stop_corners={})
    if row is None:
        return out
    try:
        s, yaw = row['route_s'], row['yaw']
        angle = yaw - tracker.point_at(s)[2]
        out.update(stop_pose_stamp=row['sim_time'], stop_route_s=s,
                   stop_heading_error_deg=round(math.degrees(math.atan2(math.sin(angle), math.cos(angle))), 4))
        # 과거 MKZ 기록은 예전 반폭 1.07m와 기존 길이를 사용한다.
        box = ready.get('ego_box')
        if box is None:
            if ready.get('ego_blueprint', 'vehicle.lincoln.mkz_2020') != 'vehicle.lincoln.mkz_2020':
                raise ValueError('차체 크기 없음')
            box = dict(length_m=4.89, width_m=2.14, forward_m=0., left_m=0., yaw_rad=0.)
            out['stop_box_source'] = 'mkz_2020_estimate'
        else:
            out['stop_box_source'] = 'ready.json'
        if not all(math.isfinite(box[k]) for k in ('length_m', 'width_m', 'forward_m', 'left_m', 'yaw_rad')) \
                or min(box['length_m'], box['width_m']) <= 0:
            raise ValueError('차체 크기 오류')
        out['stop_box'] = box
        x = row['x'] + box['forward_m'] * math.cos(yaw) - box['left_m'] * math.sin(yaw)
        y = row['y'] + box['forward_m'] * math.sin(yaw) + box['left_m'] * math.cos(yaw)
        corners = box_corners(x, y, yaw + box['yaw_rad'], box['length_m'], box['width_m'])
        depth = 0.
        for name, (px, py) in zip(('front_left', 'front_right', 'rear_right', 'rear_left'), corners):
            tracker.reset_to_s(s)
            cs, lateral = tracker.locate(px, py)
            p = tracker.point_at(cs)[3]
            lane, query = _lane_at(px, py, p['z'])
            out['stop_corners'][name] = dict(x=round(px, 4), y=round(py, 4), lane_type=lane, matched_query=query,
                                             route_s=round(cs, 4), lateral_m=round(lateral, 4))
            # 오른쪽 차로 경계에서 주행 차로 안쪽으로 들어온 길이. 지도 조회 누락과 독립 계산.
            depth = max(depth, lateral + p['lane_width'] / 2)
        out['max_driving_lane_overlap_m'] = round(depth, 4)
        lanes = {c['lane_type'] for c in out['stop_corners'].values()}
        if lanes - {None, 'Shoulder'}:
            out['vehicle_fully_on_shoulder'] = False
        elif None not in lanes:
            out['vehicle_fully_on_shoulder'] = True
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, KeyError, ValueError, OverflowError) as exc:
        out['stop_geometry_error'] = str(exc)
    return out


def _evaluate_run(run_dir, project=None, termination=None):
    run_dir = Path(run_dir)
    if project is None:
        project = next((p for p in (run_dir, *run_dir.parents) if (p / 'config/scenario.json').is_file()), Path.cwd())
    project = Path(project)
    errors = []
    rows = read_rows(run_dir / 'telemetry.csv', errors)
    events = read_jsonl(run_dir / 'events.jsonl', errors)
    gt = read_jsonl(run_dir / 'groundtruth.jsonl', errors)
    timed_gt = sorted((g for g in gt if isinstance(g.get('stamp'), (float, int))), key=lambda g: g['stamp'])
    gt_index = ([g['stamp'] for g in timed_gt], timed_gt)
    control = read_jsonl(run_dir / 'control.jsonl', errors)
    perception = read_jsonl(run_dir / 'perception.jsonl', errors)
    planning = read_jsonl(run_dir / 'planning.jsonl', errors)
    # 실행 때 저장한 설정을 우선 사용. 과거 기록은 현재 설정으로 진단만 한다.
    config_dir = run_dir / 'config'
    snapshots = all((config_dir / name).is_file() for name in ('scenario.json', 'route.json', 'traffic_lights.json'))
    if not snapshots:
        config_dir = project / 'config'
    scenario = read_json(config_dir / 'scenario.json', {}, errors)
    lights = read_json(config_dir / 'traffic_lights.json', {}, errors).get('lights', [])
    route = read_json(config_dir / 'route.json', {}, errors)
    tracker = RouteTracker(route['points'])
    saved_result = read_json(run_dir / 'result.json', {})
    manifest = read_json(run_dir / 'run_manifest.json', {})
    args = manifest.get('args', saved_result.get('args', {}))
    ready = read_json(run_dir / 'ready.json', {})
    if termination is None:
        termination = saved_result.get('end_reason')
    complete_scope = bool(manifest) and snapshots and manifest.get('configuration_unchanged') is True \
        and not args.get('zone') and not args.get('no_director', False) \
        and not args.get('map_only', False) and not args.get('no_slip_comp', False) \
        and ready.get('start_s') == 0 and ready.get('director') is True and args.get('nodes', 'auto') == 'auto'
    result = {'overall': {}, 'zones': {z: _zone_result({}, ['구간 증거 없음']) for z in ZONES},
              'pass_all': False, 'scope': args.get('zone') or 'full', 'evidence_errors': errors,
              'evaluation_scope': 'single_run_automatic', 'qualification_complete': False,
              'qualification_note': 'pass_all/RUN_PASS는 1회 자동 주행조건만 뜻한다. 최종 합격은 자료 묶음과 사람 확인이 별도다.',
              'qualification_pending': ['S2 동일 조건 dry/ice 물리 실측 연결', 'S2 동일 조건 보정 끔/켬 주행 연결',
                                        '동일 설정 3회 연속 통과', '사용자 화면 확인', '경적 실제 청취 확인']}
    if not rows:
        result['error'] = 'telemetry 없음'
        return result
    if any(b['sim_time'] <= a['sim_time'] for a, b in zip(rows, rows[1:])):
        errors.append('telemetry 시각이 증가하지 않음')
    telemetry_continuous = len(rows) > 1 and all(
        0 < b['sim_time'] - a['sim_time'] <= MAX_SAMPLE_GAP for a, b in zip(rows, rows[1:]))
    truth_complete = bool(gt) and all(nearest(gt_index, r['sim_time']) is not None for r in rows) and all(
        0 < b['stamp'] - a['stamp'] <= MAX_SAMPLE_GAP for a, b in zip(timed_gt, timed_gt[1:]))
    end = first(events, 'run_end')
    end_t = end.get('stamp') if end else None
    valid_end = isinstance(end_t, (float, int)) and rows[0]['sim_time'] <= end_t <= rows[-1]['sim_time'] + MAX_SAMPLE_GAP
    duration = (end_t if valid_end else rows[-1]['sim_time']) - rows[0]['sim_time']
    order = [e.get('zone') for e in events if e.get('event') == 'zone_enter']
    collisions = read_json(run_dir / 'collisions.json', None)
    collision_known = isinstance(collisions, list)
    collision_count = max(r['collisions'] for r in rows)
    if collision_known:
        collision_count = max(collision_count, len(collisions))
    no_collision = collision_known and not collisions and collision_count == 0
    s3 = scenario['S3_oncoming']
    c4 = first(events, 'camera_contamination_start')
    excluded = [(s3['avoid_space_s'][0] - 10, s3['avoid_space_s'][1] + 10)]
    if c4:
        excluded.append((c4['ego_s'] - 10, scenario['zones'][-1]['s_end'] + 10))
    lane_rows = [r for r in rows if not any(a <= r['route_s'] <= b for a, b in excluded)]
    max_cte = max((abs(r['cross_track_m']) for r in lane_rows), default=None)
    overall = result['overall']
    overall.update(zone_order=order, order_ok=order == list(ZONES) and valid_end,
                   duration_s=round(duration, 3), within_6min=valid_end and 0 <= duration <= 360,
                   collisions=collision_count, collision_log_present=collision_known, no_collision=no_collision,
                   max_cross_track_m_excl=max_cte, lane_ok=max_cte is not None and max_cte <= 1.0,
                   telemetry_continuous=telemetry_continuous, groundtruth_complete=truth_complete,
                   full_run_scope=complete_scope, termination=termination,
                   configuration_unchanged=manifest.get('configuration_unchanged') is True,
                   completed=valid_end and end.get('reason') == 'stopped_after_s4' and termination == 'scenario_end',
                   end_reason=end.get('reason') if end else None)
    # 정지선을 실제로 통과한 신호마다 같은 틱의 상태가 필요하다.
    red = []
    for light in lights:
        oid, line = str(light['opendrive_id']), light['stop_line']
        tracker.reset_to_s(light['route_s_stop_line'])
        stop_s, _ = tracker.locate(line['x'], line['y'])
        if rows[0]['route_s'] >= stop_s or (abs(rows[0]['route_s'] - stop_s) <= 12
                                           and bumper_gap(rows[0], line) <= 0):
            continue
        near_light = [r for r in rows if abs(r['route_s'] - stop_s) <= 12]
        crossed = next((r for r in near_light if bumper_gap(r, line) <= 0), None)
        if crossed is None:
            if max(r['route_s'] for r in rows) >= stop_s:
                red.append({'opendrive_id': oid, 'pass': False, 'red_stop': False,
                            'evidence_missing': ['정지선 통과 위치 기록']})
            continue

        def state_at(t):
            g = nearest(gt_index, t)
            return next((l.get('state') for l in g.get('traffic_lights', [])
                         if str(l.get('opendrive_id')) == oid), None) if g else None

        state_cross = state_at(crossed['sim_time'])
        stopped = [r for r in near_light if r['sim_time'] < crossed['sim_time']
                   and 0 < bumper_gap(r, line) <= 12
                   and r['speed_mps'] < 0.2 and state_at(r['sim_time']) == 'RED']
        delay = None
        if stopped:
            t_stop = stopped[-1]['sim_time']
            t_green = next((r['sim_time'] for r in rows if r['sim_time'] >= t_stop
                            and state_at(r['sim_time']) == 'GREEN'), None)
            t_go = next((r['sim_time'] for r in rows if t_green is not None and r['sim_time'] >= t_green
                         and r['speed_mps'] > 0.5), None)
            if t_green is not None and t_go is not None:
                delay = t_go - t_green
        red.append({'opendrive_id': oid, 'stop_line_route_s': stop_s,
                    'state_when_crossing': state_cross, 'red_stop': bool(stopped),
                    'stop_gap_to_line_m': bumper_gap(stopped[-1], line) if stopped else None,
                    'ran_red': state_cross == 'RED', 'start_delay_s': round(delay, 3) if delay is not None else None,
                    'pass': state_cross in ('GREEN', 'YELLOW') and
                            (not stopped or delay is not None and 0 <= delay <= 3.0)})
    overall['lights'] = red
    overall['red_light_ok'] = bool(red) and all(x['pass'] for x in red) and any(x['red_stop'] for x in red)
    zones = {z['name']: z for z in scenario['zones']}

    def zrows(name):
        z = zones[name]
        return [r for r in rows if z['s_start'] <= r['route_s'] < z['s_end']]

    def in_times(records, a, b):
        return [r for r in records if isinstance(r.get('stamp'), (int, float)) and a <= r['stamp'] <= b]

    r1 = zrows('S1')
    if r1:
        rms = math.sqrt(sum(r['cross_track_m'] ** 2 for r in r1) / len(r1))
        p1 = in_times(perception, r1[0]['sim_time'], r1[-1]['sim_time'])
        plans = in_times(planning, r1[0]['sim_time'], r1[-1]['sim_time'])
        camera_times = [p['camera_ms'] for p in p1 if isinstance(p.get('camera_ms'), (int, float))]
        weather = [nearest(gt_index, r['sim_time']) for r in r1]
        rain_night = all(g and isinstance(g.get('weather'), dict) and
                         g['weather'].get('precipitation', 0) > 0 and g['weather'].get('sun_altitude_angle', 1) < 0
                         for g in weather)
        valid_lane = sum(bool(p.get('lane', {}).get('valid')) for p in p1)
        used_lane = sum(p.get('path_source') in ('camera', 'fused') for p in plans)
        result['zones']['S1'] = _zone_result(
            {'rms': rms <= 0.35, 'rain_night_recorded': rain_night,
             'zone_started_from_beginning': ready.get('start_s') == zones['S1']['s_start'],
             'camera_usage_recorded': bool(plans) and all('path_source' in p for p in plans),
             'camera_processing_recorded': bool(p1) and len(camera_times) == len(p1),
             'zone_completed': any(e.get('event') == 'zone_exit' and e.get('zone') == 'S1' for e in events)},
            rms_cross_track_m=round(rms, 3), camera_valid_ratio=valid_lane / len(p1) if p1 else None,
            camera_used_ratio=used_lane / len(plans) if plans else None,
            camera_ms_mean=sum(camera_times) / len(camera_times) if camera_times else None)
    ice_events = [e for e in events if e.get('event') in ('ice_enter', 'ice_exit')]
    ice_in = first(ice_events, 'ice_enter')
    if ice_in:
        placed = first(events, 'ice_placed')
        t_in = ice_in['stamp']
        # 미끄러져 상자를 벗어났다 재진입한 경우도 마지막 이탈까지 평가한다.
        closed = len(ice_events) % 2 == 0 and all(
            e['event'] == ('ice_enter', 'ice_exit')[i % 2] and
            (i == 0 or ice_events[i-1]['stamp'] < e['stamp']) for i, e in enumerate(ice_events))
        t_out = ice_events[-1]['stamp'] if closed else rows[-1]['sim_time']
        r2 = [r for r in rows if t_in <= r['sim_time'] <= t_out + 2]
        c2 = []
        for i in range(0, len(ice_events), 2):
            last = ice_events[i+1]['stamp'] if i+1 < len(ice_events) else t_out
            c2.extend(in_times(control, ice_events[i]['stamp'], last))
        heading = [abs(math.degrees(math.atan2(math.sin(r['yaw'] - tracker.point_at(r['route_s'])[2]),
                                               math.cos(r['yaw'] - tracker.point_at(r['route_s'])[2])))) for r in r2]
        cte = max((abs(r['cross_track_m']) for r in r2), default=None)
        slip = [c for c in c2 if c.get('slip_state') == 'SLIP']
        checks = {'ice_exit_recorded': closed and rows[0]['sim_time'] <= t_in and t_out <= rows[-1]['sim_time'],
                  'ice_configuration_recorded': placed is not None and
                      placed.get('friction') == scenario['S2_ice']['friction'] and
                      placed.get('s') == [scenario['S2_ice']['s_start'], scenario['S2_ice']['s_end']],
                  'center_error': cte is not None and cte <= 1.0,
                  'heading_error': bool(heading) and max(heading) < 30.0,
                  'slip_detected': bool(slip),
                  'compensation_on': bool(c2) and all(c.get('slip_compensation') is True for c in c2)}
        result['zones']['S2'] = _zone_result(checks,
            comparison_verified=False,
            qualification_pending=list(S2_PENDING), ice_entries=sum(e['event'] == 'ice_enter' for e in ice_events),
            pass_dynamic=all(checks.values()), max_cross_track_m=cte,
            max_heading_error_deg=max(heading) if heading else None, slip_detected_records=len(slip))
    gaps = []
    for g in gt:
        for o in g.get('actors', []):
            if o.get('role') != 'oncoming':
                continue
            e = g['ego']
            gaps.append((g['stamp'], box_gap(box_corners(e['x'], e['y'], e['yaw'], *EGO_SIZE),
                         box_corners(o['x'], o['y'], o['yaw'], *o['size_m'][:2])), o['base_x']))
    if gaps:
        passed = next((t for t, _, bx in gaps if bx < -3.0), None)
        back = next((r['sim_time'] - passed for r in rows if passed is not None and r['sim_time'] >= passed
                     and abs(r['cross_track_m']) < 0.5 and r['speed_mps'] > 1.0), None)
        gap = min(g[1] for g in gaps)
        result['zones']['S3'] = _zone_result(
            {'clearance': gap >= 0.5, 'passed_and_returned': back is not None and back <= 10.0,
             'encounter_recorded': any(bx > 3.0 for _, _, bx in gaps),
             'encounter_continuous': len(gaps) > 1 and all(
                 0 < b[0] - a[0] <= MAX_SAMPLE_GAP for a, b in zip(gaps, gaps[1:])),
             'no_collision': no_collision}, min_box_gap_m=round(gap, 3), return_to_lane_s=back)
    pin, pout = first(events, 'pedestrian_in_path'), first(events, 'pedestrian_clear_path')
    if pin:
        t = pin['stamp']
        # 최대 제동 명령의 발행 시각과 실제 적용 시각을 따로 잰다. 예전 제동은 반응이 아니다.
        entry = event_control_time(pin)
        brake_index = next((i for i, c in enumerate(control) if entry <= c.get('stamp', -1) <= entry + 0.2 + 1e-6
                            and c.get('brake', 0) >= 1.0 - 1e-6), None)
        brake = control[brake_index] if brake_index is not None else None
        applied = next((r for r in rows if t <= r['sim_time'] <= t + 0.3 and r['brake'] >= 1.0 - 1e-6), None)
        # 진입 직후 명령이 이미 걸려 있던 최대 제동의 반복인지 구분한다.
        # 진입 전 명령만으로 0.2초 이내 명령 조건을 채우지는 않는다.
        brake_start = brake['stamp'] if brake else None
        if brake_index is not None:
            for i in range(brake_index - 1, -1, -1):
                c = control[i]
                if not 0 <= brake_start - c.get('stamp', -1) <= MAX_SAMPLE_GAP or c.get('brake', 0) < 1.0 - 1e-6:
                    break
                brake_start = c['stamp']
        window = [r for r in rows if t <= r['sim_time'] <= t + 8]
        horn = any(flag(r, 'horn') for r in window)
        # 진입 전에는 최소 재생 시간 안에 시작한 것만 인정한다. 양 끝의 부동소수 오차만 허용한다.
        sound_start = min((r['sim_time'] for r in rows if flag(r, 'horn_sound')
                           and t - HORN_SECONDS - 1e-9 <= r['sim_time'] <= t + 8 + 1e-9), default=None)
        sound = sound_start is not None
        hazard = any(flag(r, 'hazard_lights') for r in window)
        g = nearest(gt_index, t)
        followers = [a for a in g.get('actors', []) if a.get('role') == 'follower'] if g else []
        foll_d = min((a['distance_m'] for a in followers if isinstance(a.get('distance_m'), (int, float))
                      and math.isfinite(a['distance_m'])), default=None)
        restart = next((r for r in rows if pout and r['sim_time'] > pout['stamp'] and r['speed_mps'] > 1.0), None)
        stopped = any(t <= r['sim_time'] <= (restart['sim_time'] if restart else rows[-1]['sim_time'])
                      and r['speed_mps'] < 0.2 for r in rows)
        lat = brake['stamp'] - entry if brake else None
        result['zones']['S5'] = _zone_result(
            {'max_brake_command_within_0_2s': lat is not None and 0 <= lat <= 0.2 + 1e-6,
             'applied_max_brake': applied is not None, 'no_collision': no_collision,
             'horn_command': horn, 'horn_playback_requested': sound,
             'follower_evidence': foll_d is not None and math.isfinite(foll_d),
             'hazard_when_required': foll_d is not None and (foll_d > 100 or hazard),
             'stopped_and_restarted_after_clear': stopped and restart is not None},
            brake_latency_s=round(lat, 4) if lat is not None else None,
            continuous_brake_command_start_offset_s=round(brake_start - entry, 4) if brake else None,
            horn_playback_start_offset_s=round(sound_start - t, 4) if sound else None,
            applied_brake_latency_s=round(applied['sim_time'] - t, 4) if applied else None,
            follower_distance_m=foll_d, horn=horn, horn_playback_requested=sound, hazard=hazard,
            restarted=restart is not None)
    if c4:
        t = c4['stamp']
        failed = next((p['stamp'] for p in perception if isinstance(p.get('stamp'), (int, float))
                       and p['stamp'] >= t and sensor_status(p, 'front_camera') == 'FAILED'), None)
        after = [r for r in rows if r['sim_time'] >= t]
        hazard = any(flag(r, 'hazard_lights') for r in after)
        def on_shoulder(row):
            sample = nearest(gt_index, row['sim_time'])
            return sample is not None and sample.get('ego', {}).get('lane_type') == 'Shoulder'

        stop = next((r for r in after if r['speed_mps'] < 0.1 and r['cross_track_m'] < 0
                     and on_shoulder(r)), None)
        # 첫 정지 시각은 그대로 재고, 차체는 종료 시각까지 안정된 마지막 자세로 잰다.
        pose = next((r for r in reversed(after) if not valid_end or r['sim_time'] <= end_t), None)
        if pose and pose['speed_mps'] >= 0.1:
            pose = stop
        result['zones']['S4'] = _zone_result(
            {'healthy_before_contamination': _healthy_before_contamination(perception, t),
             'failed_within_1_5s': failed is not None and 0 <= failed - t <= 1.5,
             'hazard': hazard, 'shoulder_stop_within_30s': stop is not None and stop['sim_time'] - t <= 30,
             'no_collision': no_collision},
            camera_failed_after_s=round(failed - t, 3) if failed is not None else None,
            hazard=hazard, shoulder_stop_after_s=round(stop['sim_time'] - t, 3) if stop else None,
            stop_cross_track_m=stop['cross_track_m'] if stop else None,
            shoulder_check='ego_origin_map_lane_type', **shoulder_metrics(pose, ready, tracker))
    result['pass_all'] = not errors and all(overall.get(k) for k in
        ('full_run_scope', 'completed', 'order_ok', 'within_6min', 'no_collision', 'lane_ok', 'red_light_ok',
         'telemetry_continuous', 'groundtruth_complete')) \
        and all(result['zones'][z]['pass'] for z in ZONES)
    return result


def evaluate_run(run_dir, project=None, termination=None):
    try:
        return _evaluate_run(run_dir, project, termination)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        # 깨진/다른 형식 기록도 통과로 해석하지 않는다.
        return {'pass_all': False, 'error': f'기록 형식 오류: {type(exc).__name__}: {exc}',
                'overall': {}, 'zones': {z: _zone_result({}, ['기록 형식 오류']) for z in ZONES}}


def main():
    run = Path(sys.argv[1])
    project = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(evaluate_run(run, project), indent=1, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
