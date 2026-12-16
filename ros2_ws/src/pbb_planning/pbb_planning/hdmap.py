"""서버 없이 OpenDRIVE와 내비게이션 경로만 읽는다."""
import json
import math
from pathlib import Path

import carla

from .route import Road, Route, Signal


def temporary_route(city):
    w = city.get_waypoint_xodr(18, -1, 5.)
    result = [w]
    for _ in range(500):
        yaw = w.transform.rotation.yaw

        def angle(v):
            return abs((v.transform.rotation.yaw-yaw+180) % 360-180)

        w = min((v for v in w.next(1.) if v.lane_width >= 3.2 and angle(v) < 20),
                key=lambda v: (angle(v), v.road_id, v.lane_id, v.s))
        result.append(w)
    return result


def road_info(w):
    right = w.get_right_lane()
    other = 0.
    if right and right.lane_type == carla.LaneType.Driving:
        other = right.lane_width
        right = right.get_right_lane()
    # 연석 앞까지 갓길이 두 띠로 나뉜 도로도 있다. 연석·보도는 넘지 않는다.
    shoulder = 0.
    while right and right.lane_type == carla.LaneType.Shoulder and not w.is_junction:
        shoulder += right.lane_width
        marking = right.right_lane_marking
        if marking and marking.type == carla.LaneMarkingType.Curb:
            break
        right = right.get_right_lane()
    return Road(w.lane_width, shoulder, w.is_junction, w.road_id, w.lane_id, other)


def fixed_signals(route, data):
    if isinstance(data, dict):
        data = data.get('lights', data.get('traffic_lights', data.get('signals')))
    result = []
    for light in data:
        stop = light.get('stop_line', light.get('stop_line_map', light.get('stop')))
        if isinstance(stop, dict):
            p = (stop['x'], stop['y'], stop.get('z', 0.))
        else:
            p = (stop[0], stop[1], stop[2] if len(stop) > 2 else 0.)
        for i, road in enumerate(route.roads[:-1]):
            if ((road.road_id, road.lane_id) != (int(light['road_id']), int(light['lane_id']))
                    or math.dist(p[:2], route.xy[i]) > 5):
                continue
            s, _ = route.project(*p[:2], route.s[i], 6., 6.)
            signal = Signal(str(light['opendrive_id']), s, p)
            if signal not in result:
                result.append(signal)
    return sorted(result, key=lambda l: l.s)


def estimated_signals(route, waypoints):
    # 신호 고정 파일이 없을 때만 교차로 입구를 임시 정지선으로 사용
    result = []
    for i, w in enumerate(waypoints[1:], 1):
        if not w.is_junction or waypoints[i-1].is_junction:
            continue
        previous = waypoints[max(0, i-4)]
        for lm in previous.get_landmarks_of_type(12., '1000001'):
            if lm.waypoint.road_id == w.road_id and lm.waypoint.lane_id == w.lane_id:
                s = float(route.s[i-1])
                result.append(Signal(lm.id, s, route.point(s)))
                break
    return result


def load_route(config_dir, xodr):
    city = carla.Map('Town10HD', Path(xodr).read_text())
    path = Path(config_dir) / 'route.json'
    if path.exists():
        data = json.loads(path.read_text())
        if data['frame'] != 'map' or data['map'] != 'Town10HD':
            raise ValueError('경로 지도 또는 좌표계 오류')
        points = data['points']
        xyz = [(p['x'], p['y'], p['z']) for p in points]
        waypoints = [city.get_waypoint(carla.Location(x=x, y=-y, z=z)) for x, y, z in xyz]
    else:
        waypoints = temporary_route(city)
        xyz = [(p.x, -p.y, p.z) for p in (w.transform.location for w in waypoints)]
    settings = Path(config_dir) / 'planning.json'
    config = json.loads(settings.read_text()) if settings.exists() else {}
    route = Route(xyz, [road_info(w) for w in waypoints],
                  curve_lateral_accel_mps2=config.get('curve_lateral_accel_mps2', Route.DEFAULT_CURVE_ACCEL))
    if path.exists():
        ice = config.get('ice_caution')
        if ice:
            start, end = ice['start_s'], ice['end_s']
            settle = start-ice['settle_before_m']
            if not (0 <= settle <= start < end <= route.length and 0 < ice['limit_kmh'] <= 50.4):
                raise ValueError('결빙 주의 구간 또는 제한속도 오류')
            route.ice_zone = (settle, end, ice['limit_kmh']/3.6)
    signals = Path(config_dir) / 'traffic_lights.json'
    route.signals = (fixed_signals(route, json.loads(signals.read_text()))
                     if signals.exists() else estimated_signals(route, waypoints))
    return route
