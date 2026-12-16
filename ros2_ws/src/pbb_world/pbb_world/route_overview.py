"""위에서 본 경로 그림. 구간마다 색을 다르게.

실행: python -m pbb_world.route_overview runs/world/route_overview.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = {'S1': (200, 80, 0), 'S2': (255, 200, 0), 'S3': (0, 0, 220),
          'S5': (0, 140, 255), 'S4': (160, 0, 160)}
SCALE = 5
OX, OY = 130, 95      # map 좌표 이동량


def px(x, y):
    # map 좌표(y 위쪽)를 그림 좌표로
    return int((x + OX) * SCALE), int((OY - y) * SCALE)


def draw(route, scenario, lights=None, road_map=None):
    img = np.full((250 * SCALE, 260 * SCALE, 3), 255, np.uint8)
    if road_map is not None:
        for w in road_map.generate_waypoints(2.0):
            loc = w.transform.location
            cv2.circle(img, px(loc.x, -loc.y), 1, (205, 205, 205), -1)
    pts = route['points']
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, px(a['x'], a['y']), px(b['x'], b['y']), (90, 90, 90), 3)
    for zone in scenario['zones']:
        seg = [p for p in pts if zone['s_start'] <= p['s'] <= zone['s_end']]
        for a, b in zip(seg, seg[1:]):
            cv2.line(img, px(a['x'], a['y']), px(b['x'], b['y']), COLORS[zone['name']], 9)
        if seg:
            mid = seg[len(seg) // 2]
            cv2.putText(img, zone['name'], px(mid['x'] + 4, mid['y'] + 4), 0, 1.4,
                        COLORS[zone['name']], 3)
    ice = scenario.get('S2_ice')
    if ice:
        seg = [p for p in pts if ice['s_start'] <= p['s'] <= ice['s_end']]
        for a, b in zip(seg, seg[1:]):
            cv2.line(img, px(a['x'], a['y']), px(b['x'], b['y']), (255, 255, 120), 3)
    start = pts[0]
    cv2.circle(img, px(start['x'], start['y']), 12, (0, 170, 0), -1)
    cv2.putText(img, 'START', px(start['x'] - 10, start['y'] - 6), 0, 1.0, (0, 140, 0), 2)
    end = pts[-1]
    cv2.circle(img, px(end['x'], end['y']), 10, (0, 0, 0), 2)
    for light in (lights or {}).get('lights', []):
        for head in light.get('heads', []):
            cv2.circle(img, px(head['x'], head['y']), 6, (0, 0, 255), -1)
        stop = light.get('stop_line')
        if stop:
            cv2.drawMarker(img, px(stop['x'], stop['y']), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
            cv2.putText(img, 'TL ' + light['opendrive_id'], px(stop['x'] + 3, stop['y'] - 3), 0, 0.9,
                        (0, 0, 255), 2)
    for k in range(0, 801, 100):
        p = min(pts, key=lambda q: abs(q['s'] - k))
        cv2.putText(img, f's{k}', px(p['x'] - 8, p['y'] + 6), 0, 0.7, (0, 0, 0), 2)
    cv2.putText(img, 'Town10HD route  (map frame, north up)', (20, 40), 0, 1.0, (0, 0, 0), 2)
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'runs/world/route_overview.png'
    route = json.loads(Path('config/route.json').read_text())
    scenario = json.loads(Path('config/scenario.json').read_text())
    lights_file = Path('config/traffic_lights.json')
    lights = json.loads(lights_file.read_text()) if lights_file.exists() else None
    try:
        from .route_build import load_map
        road_map = load_map()
    except Exception:
        road_map = None
    cv2.imwrite(out, draw(route, scenario, lights, road_map))
    print('그림 저장:', out)


if __name__ == '__main__':
    main()
