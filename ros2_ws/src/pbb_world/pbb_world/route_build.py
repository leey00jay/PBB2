"""Town10HD 시연 경로 만들기 (서버 없이 지도 파일만 사용).

실행: python -m pbb_world.route_build  -> config/route.json, 신호 초안 출력
"""
import json
import math
import sys
from pathlib import Path

XODR = '/home/leey00jae/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD.xodr'

# 바깥 순환로를 한 바퀴. 오른쪽(갓길 쪽) 차로.
START = (1, -2, 40.0)          # road, lane, s
ROADS = [1, 2, 3, 0, 10, 17, 7, 6, 5, 4, 8, 1]
END_S = 30.0                   # 마지막 road 1에서 멈출 s (출발점 10m 앞)
SPACING = 1.0


def load_map(path=XODR):
    import carla
    return carla.Map('Town10HD', Path(path).read_text())


def exit_waypoint(w, limit=80):
    # 교차로 안이면 빠져나간 첫 지점
    for _ in range(limit):
        if not w.is_junction:
            return w
        nxt = w.next(1.0)
        if not nxt:
            return None
        w = nxt[0]
    return None


def build_route(road_map, start=START, roads=ROADS, end_s=END_S, max_points=3000):
    w = road_map.get_waypoint_xodr(*start)
    if w is None:
        raise ValueError('출발 지점이 지도에 없음')
    route = [w]
    k = 0
    while len(route) < max_points:
        cur = route[-1]
        choices = cur.next(SPACING)
        if not choices:
            raise ValueError(f'길이 끊김: road {cur.road_id}')
        if len(choices) > 1:
            want = roads[k + 1] if k + 1 < len(roads) else None
            good = []
            for c in choices:
                e = exit_waypoint(c)
                if e is not None and e.road_id == want:
                    good.append((abs(e.lane_id), c))
            if not good:
                raise ValueError(f'road {cur.road_id}에서 {want}로 가는 길 없음')
            # 바깥(오른쪽) 차로 우선
            good.sort(key=lambda t: -t[0])
            nxt = good[0][1]
        else:
            nxt = choices[0]
        if not nxt.is_junction and nxt.road_id != cur.road_id:
            if k + 1 < len(roads) and nxt.road_id == roads[k + 1]:
                k += 1
            elif nxt.road_id != roads[k]:
                raise ValueError(f'예상 밖 도로 {nxt.road_id}')
        route.append(nxt)
        if k == len(roads) - 1 and not nxt.is_junction and nxt.s >= end_s:
            break
    return route


def to_map_points(route, spacing=SPACING):
    """웨이포인트를 map 좌표로 바꾸고 1m 간격으로 다시 찍는다."""
    raw = []
    for w in route:
        loc = w.transform.location
        raw.append((loc.x, -loc.y, loc.z, -math.radians(w.transform.rotation.yaw), w))
    acc = [0.0]
    for a, b in zip(raw, raw[1:]):
        acc.append(acc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    points = []
    j = 0
    s = 0.0
    while s <= acc[-1] + 1e-6:
        while j < len(raw) - 2 and acc[j + 1] < s:
            j += 1
        a, b = raw[j], raw[j + 1]
        t = 0.0 if acc[j + 1] == acc[j] else (s - acc[j]) / (acc[j + 1] - acc[j])
        t = max(0.0, min(1.0, t))
        dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        yaw = a[3] + t * dyaw
        w = a[4] if t < 0.5 else b[4]
        points.append({'x': round(a[0] + t * (b[0] - a[0]), 3),
                       'y': round(a[1] + t * (b[1] - a[1]), 3),
                       'z': round(a[2] + t * (b[2] - a[2]), 3),
                       'yaw': round(math.atan2(math.sin(yaw), math.cos(yaw)), 5),
                       's': round(s, 3), 'road_id': w.road_id, 'lane_id': w.lane_id,
                       'junction': bool(w.is_junction), 'lane_width': round(w.lane_width, 3)})
        s += spacing
    return points


def segments(points):
    # 같은 (road, lane, 교차로) 덩어리로 묶기
    out = []
    for p in points:
        key = (p['road_id'], p['lane_id'], p['junction'])
        if out and out[-1]['key'] == key:
            out[-1]['s_end'] = p['s']
        else:
            out.append({'key': key, 's_start': p['s'], 's_end': p['s']})
    return out


def light_landmarks(road_map, route, points):
    """경로가 들어가는 신호 교차로마다 그 차로에 걸린 신호 id (지도 정보)."""
    found = []
    acc = [0.0]
    for a, b in zip(route, route[1:]):
        acc.append(acc[-1] + a.transform.location.distance(b.transform.location))
    for i in range(1, len(route)):
        if route[i].is_junction and not route[i - 1].is_junction:
            before = route[max(0, i - 5)]
            marks = before.get_landmarks_of_type(60.0, '1000001', False)
            ids = sorted({m.id for m in marks})
            if ids:
                found.append({'entry_s': round(acc[i], 2),
                              'junction_road': route[i].road_id,
                              'approach_road': route[i - 1].road_id,
                              'approach_lane': route[i - 1].lane_id,
                              'landmark_ids': ids,
                              'landmarks': [{'id': m.id, 'road_id': m.road_id, 's': m.s,
                                             'x': m.transform.location.x,
                                             'y': -m.transform.location.y,
                                             'z': m.transform.location.z} for m in marks]})
    return found


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('config/route.json')
    road_map = load_map()
    route = build_route(road_map)
    points = to_map_points(route)
    data = {'map': 'Town10HD', 'frame': 'map', 'spacing_m': SPACING,
            'length_m': points[-1]['s'],
            'note': 'map = CARLA x, -y, z; yaw = -radians(CARLA yaw). 바깥 순환로 한 바퀴, 오른쪽 차로',
            'start': {'road_id': START[0], 'lane_id': START[1], 's': START[2]},
            'points': points}
    out.write_text(json.dumps(data, indent=1) + '\n')
    print(f'경로 저장: {out} 길이 {points[-1]["s"]:.1f} m, 점 {len(points)}개')
    for seg in segments(points):
        road, lane, junc = seg['key']
        print(f'  {"교차로" if junc else "도로"} {road} 차로 {lane}: s {seg["s_start"]:.0f} ~ {seg["s_end"]:.0f}')
    for item in light_landmarks(road_map, route, points):
        print('  신호', item['junction_road'], 's', round(item['entry_s']), item['landmark_ids'])


if __name__ == '__main__':
    main()
