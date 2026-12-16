"""경로 위 신호등 고정 정보 뽑기 (CARLA 서버 필요). 신호 상태는 넣지 않는다.

실행: tools/carla_lock.sh world python -m pbb_world.lights_probe --port 2200
"""
import argparse
import json
import math
from pathlib import Path

from .route_geometry import RouteTracker

# trf_1 정차 영상에서 읽은 정지선 중심 행과 같은 시각 자차 s.
# 카메라 장착 위치와 초점 거리(픽셀)는 config/sensors.json 기준.
STOP_ROWS = {'958': (119.37, 356), '943': (352.16, 469), '962': (481.65, 356)}
SOURCE = 'CARLA 0.9.16 OpenDRIVE junction entry, trf_1 HUD painted lines, get_light_boxes'


def locate_stop_line(road_map, tracker, light, camera):
    """접근 차로에서 교차로 경계를 1mm까지 좁히고 노면에 칠한 선을 경로에 투영한다."""
    import carla
    oid = light['opendrive_id']
    ref = light['route_s_stop_line'] - 4
    x, y, _, _ = tracker.point_at(ref)
    start = road_map.get_waypoint(carla.Location(x=x, y=-y))
    if start.is_junction or (start.road_id, start.lane_id) != (light['road_id'], light['lane_id']):
        raise ValueError(f'{oid} 접근 차로 불일치')
    lo, hi = 0., 16.
    if not start.next(hi)[0].is_junction:
        raise ValueError(f'{oid} 교차로 입구 없음')
    while hi - lo > .001:
        mid = (lo + hi) / 2
        if start.next(mid)[0].is_junction:
            hi = mid
        else:
            lo = mid
    edge = start.next(lo)[0].transform.location
    tracker.reset_to_s(ref)
    entry, _ = tracker.locate(edge.x, -edge.y)
    ego_s, row = STOP_ROWS[oid]
    focal = camera['width'] / (2 * math.tan(math.radians(camera['fov_deg']) / 2))
    stop_s = round(ego_s + camera['x_m'] + camera['z_m'] * focal / (row - camera['height'] / 2), 1)
    if abs(stop_s - entry) > 3:
        raise ValueError(f'{oid} 교차로 입구와 흰 선 불일치')
    x, y, yaw, raw = tracker.point_at(stop_s)
    light.update(junction_entry_s=round(entry, 2), route_s_stop_line=stop_s,
                 stop_line=dict(x=round(x, 4), y=round(y, 4), z=raw['z'], yaw=round(yaw, 5)))



def to_map(loc):
    return {'x': round(loc.x, 3), 'y': round(-loc.y, 3), 'z': round(loc.z, 3)}


def route_s_near(points, x, y, max_dist=2.5):
    best = min(points, key=lambda p: math.hypot(p['x'] - x, p['y'] - y))
    d = math.hypot(best['x'] - x, best['y'] - y)
    return (best, d) if d <= max_dist else (None, d)


def extract(world, route):
    points = route['points']
    lights = []
    for tl in world.get_actors().filter('traffic.traffic_light'):
        for stop in tl.get_stop_waypoints():
            loc = stop.transform.location
            near, dist = route_s_near(points, loc.x, -loc.y)
            if near is None or near['road_id'] != stop.road_id or near['lane_id'] != stop.lane_id:
                continue
            heads = []
            for box in tl.get_light_boxes():
                heads.append(dict(to_map(box.location),
                                  height_m=round(2 * box.extent.z, 3),
                                  width_m=round(2 * max(box.extent.x, box.extent.y), 3)))
            lights.append({
                'opendrive_id': str(tl.get_opendrive_id()),
                'route_s_stop_line': near['s'],
                'stop_line': dict(to_map(loc), yaw=round(-math.radians(stop.transform.rotation.yaw), 5)),
                'road_id': stop.road_id, 'lane_id': stop.lane_id,
                'lane_width_m': round(stop.lane_width, 3),
                'pole': to_map(tl.get_transform().location),
                'heads': heads,
                'group_opendrive_ids': sorted(str(g.get_opendrive_id()) for g in tl.get_group_traffic_lights()),
            })
    tracker = RouteTracker(points)
    camera = json.loads(Path('config/sensors.json').read_text())['front_camera']
    road_map = world.get_map()
    for light in lights:
        locate_stop_line(road_map, tracker, light, camera)
    lights.sort(key=lambda l: l['route_s_stop_line'])
    return {'map': 'Town10HD', 'frame': 'map',
            'note': '고정 정보만(HD맵 층). 신호 상태 없음. stop_line은 자차 차로 정지선, heads는 신호등 머리(상자 중심)',
            'source': SOURCE,
            'lights': lights}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=2200)
    ap.add_argument('--out', default='config/traffic_lights.json')
    ap.add_argument('--log-dir', default='runs/world/lights_probe')
    args = ap.parse_args()
    import carla
    from .carla_server import start_server, wait_server, stop_process
    from .world_setup import prepare_world, clear_parked_map_vehicles
    proc = start_server(args.port, args.log_dir, headless=True)
    try:
        print('CARLA 시작 중...', flush=True)
        print('연결:', wait_server(args.port, proc), flush=True)
        client = carla.Client('127.0.0.1', args.port)
        client.set_timeout(20.0)
        world, original = prepare_world(client)
        try:
            clear_parked_map_vehicles(world)
            route = json.loads(Path('config/route.json').read_text())
            data = extract(world, route)
        finally:
            world.apply_settings(original)
        Path(args.out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
        for l in data['lights']:
            print(f"신호 {l['opendrive_id']}: 정지선 s={l['route_s_stop_line']:.1f}, 머리 {len(l['heads'])}개")
    finally:
        stop_process(proc)
        print('CARLA 종료', flush=True)


if __name__ == '__main__':
    main()
