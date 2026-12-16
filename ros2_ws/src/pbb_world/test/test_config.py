# 경로·시나리오·신호 설정 파일 검사 (서버 없이)
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return json.loads((ROOT / 'config' / name).read_text())


def test_route_spacing_and_heading():
    route = load('route.json')
    pts = route['points']
    assert route['frame'] == 'map' and route['map'] == 'Town10HD'
    assert 700 <= pts[-1]['s'] <= 1500
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b['x'] - a['x'], b['y'] - a['y'])
        assert 0.9 <= d <= 1.05
        # 진행 방향과 yaw가 맞아야 함
        heading = math.atan2(b['y'] - a['y'], b['x'] - a['x'])
        diff = math.atan2(math.sin(heading - a['yaw']), math.cos(heading - a['yaw']))
        assert abs(diff) < math.radians(15)


def test_zones_in_order():
    sc = load('scenario.json')
    names = [z['name'] for z in sc['zones']]
    assert names == ['S1', 'S2', 'S3', 'S5', 'S4']
    end = load('route.json')['points'][-1]['s']
    prev = -1
    for z in sc['zones']:
        assert prev <= z['s_start'] < z['s_end'] <= end
        prev = z['s_end']


def test_first_light_inside_or_right_after_s1():
    sc = load('scenario.json')
    lights = load('traffic_lights.json')['lights']
    first = lights[0]
    assert first['opendrive_id'] == sc['first_red_light']['opendrive_id']
    s1 = sc['zones'][0]
    assert first['route_s_stop_line'] <= s1['s_end'] + 30


def test_lights_have_no_state():
    text = (ROOT / 'config' / 'traffic_lights.json').read_text().lower()
    for word in ('"state"', 'red', 'green', 'yellow'):
        assert word not in text


def test_painted_lines_on_approach_to_each_junction():
    from pbb_world.lights_probe import locate_stop_line
    from pbb_world.redlight import bumper_gap
    from pbb_world.route_build import load_map
    from pbb_world.route_geometry import RouteTracker
    road_map = load_map()
    tr = RouteTracker(load('route.json')['points'])
    lights = load('traffic_lights.json')['lights']
    fr = load('scenario.json')['first_red_light']
    assert lights[0]['route_s_stop_line'] == fr['stop_line_s']
    assert lights[0]['junction_entry_s'] == fr['junction_entry_s']
    for light in lights:
        copy = dict(light)
        locate_stop_line(road_map, tr, copy, load('sensors.json')['front_camera'])
        assert copy == light
        s = light['route_s_stop_line']
        assert light['junction_entry_s'] <= s < light['junction_entry_s'] + 3
        x, y, yaw, _ = tr.point_at(s - 3.2)
        gap = bumper_gap(dict(x=x, y=y, yaw=yaw), light['stop_line'])
        assert .74 < gap < .76
