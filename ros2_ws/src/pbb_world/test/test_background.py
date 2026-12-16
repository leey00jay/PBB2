"""서버 없이 Town10HD 도로 연결 및 모의 Traffic Manager를 확인한다."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from pbb_world import background as bg
from pbb_world import director
from pbb_world.groundtruth import TruthWriter
from pbb_world.props import friction_box
from pbb_world.route_build import load_map
from pbb_world.route_geometry import RouteTracker
from pbb_world.sync_log import SyncLog

carla = pytest.importorskip('carla')
ROOT = Path(__file__).resolve().parents[4]
ROUTE = json.loads((ROOT / 'config/route.json').read_text())
MAP = load_map()


def test_seed_placement_and_protected_paths():
    ice = json.loads((ROOT / 'config/scenario.json').read_text())['S2_ice']
    _, geom = friction_box(Mock(), RouteTracker(ROUTE['points']), ice['s_start'], ice['s_end'], ice['friction'])
    areas = bg.SceneAreas(ROUTE, geom)
    for s in (214, 240, 252, 280, 315, 398, 430, 557, 750):
        p = ROUTE['points'][s]
        assert areas.contains(p['x'], -p['y'])
    cars, tracks = bg.layout(MAP, ROUTE, 9, 0)
    assert cars == bg.layout(MAP, ROUTE, 9, 0)[0]
    assert cars != bg.layout(MAP, ROUTE, 8, 0)[0]
    assert 20 <= len(cars) <= 26
    assert [c['role'] for c in cars[:5]] == ['lead', 'side', 'rear', 'opposite', 'cross']
    for c in cars:
        assert 40 <= c['speed_kmh'] <= 50
        w = MAP.get_waypoint_xodr(c['road'], c['lane'], c['s'])
        p = w.transform.location
        assert not w.is_junction and not areas.contains(p.x, p.y)
        if c['role'] == 'lead':
            assert bg.lane(w) == (1, -2)
            assert p.distance(MAP.get_waypoint_xodr(1, -2, 40.).transform.location) >= 30
    for path in tracks + [bg.trace(MAP.get_waypoint_xodr(1, -1, 42.), bg.TURN)]:
        for w in path:
            p, f = w.transform.location, w.transform.get_forward_vector()
            for dist in (0., 6., 12.):
                assert not areas.contains(p.x + f.x * dist, p.y + f.y * dist)


def fake_director(monkeypatch):
    tm = Mock()
    actors = []
    world = Mock()
    world.get_map.return_value = MAP
    monkeypatch.setattr(bg, 'port_free', lambda port: port == 12103)

    def spawn(bp, tf):
        assert tf.location.z > .25
        actor = Mock(id=100 + len(actors), is_alive=True, type_id='vehicle.audi.a2')
        actor.get_transform.return_value = tf
        actor.get_velocity.return_value = carla.Vector3D()
        actor.get_control.return_value = carla.VehicleControl()
        actor.bounding_box = carla.BoundingBox()
        actors.append(actor)
        return actor

    world.try_spawn_actor.side_effect = spawn
    b = NS(seed=9, sync_log=SyncLog(None), route=ROUTE, choices={}, get_parameter=lambda _: NS(value=2100),
           client=NS(get_trafficmanager=Mock(return_value=tm)))
    ego = NS(id=7, get_velocity=carla.Vector3D, get_transform=lambda: MAP.get_waypoint_xodr(1, -2, 40.).transform)
    s4 = json.loads((ROOT / 'config/scenario.json').read_text())['S4_contamination']
    return NS(b=b, world=world, ego=ego, enabled=lambda zone: True, start_s=0, roles={}, carla=carla,
              s4=s4, walker_state='wait', _log=Mock(), ticks=10,
              weather_now={'sun_altitude_angle': -20.}), tm, actors


def test_tm_placement_record_guard_and_shutdown(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.b.client.get_trafficmanager.assert_called_once_with(12103)
    tm.set_synchronous_mode.assert_called_once_with(True)
    tm.set_random_device_seed.assert_called_once_with(9)
    assert len(actors) == d.b.choices['traffic']['initial'] == 22
    snap = NS(find=lambda key: d.ego if key == 7 else actors[key-100] if key < 100+len(actors) else None,
              timestamp=NS(elapsed_seconds=1.), frame=1)
    traffic.update(snap, 43)
    tm.force_lane_change.assert_not_called()
    d.ticks += 40
    assert len(actors) == 22
    traffic.update(snap, 44)
    assert len(actors) == d.b.choices['traffic']['planned'] == 23
    tm.distance_to_leading_vehicle.assert_called_with(actors[-1], 18.)
    assert tm.set_path.call_count == len(actors)
    for actor in actors:
        actor.set_autopilot.assert_called_once_with(True, 12103)
        tm.ignore_lights_percentage.assert_any_call(actor, 0.)
        tm.ignore_vehicles_percentage.assert_any_call(actor, 0.)
        tm.ignore_walkers_percentage.assert_any_call(actor, 0.)
    writer = TruthWriter.__new__(TruthWriter)
    writer.carla, writer.world, writer.map = carla, d.world, MAP
    writer.roles, writer.info, writer.lights, writer.ego = d.roles, {}, [], NS(id=7)
    d.world.get_actors.return_value = actors
    d.world.get_weather.return_value = carla.WeatherParameters()
    data = writer.collect(snap, actors[0])
    assert len(data['actors']) == 23 and all(a['role'] == 'background' for a in data['actors'])
    # 출발 직후에만 좌회전 준비. 진입 30m 안에서는 빈 차로여도 강제 변경하지 않는다.
    tm.force_lane_change.assert_called_once_with(actors[0], False)
    tm.force_lane_change.reset_mock()
    d.ticks += 30
    actors[0].get_transform.return_value = MAP.get_waypoint_xodr(1, -2, 92.).transform
    side = actors[1].get_transform.return_value
    actors[1].get_transform.return_value = MAP.get_waypoint_xodr(1, -1, 94.).transform
    traffic.update(snap, 45)
    tm.force_lane_change.assert_not_called()
    actors[1].get_transform.return_value = side
    traffic.update(snap, 46)
    tm.force_lane_change.assert_not_called()
    # trf_1의 첫 차가 직진하지 않도록 좌회전 출구를 다시 지정한다.
    actors[0].get_transform.return_value = MAP.get_waypoint_xodr(2, -1, 5.).transform
    traffic.update(snap, 110)
    assert tm.set_path.call_args.args[1][:2] == [
        traffic.connectors[(2, -1), (21, 5)], traffic.targets[21, 5]]
    # 반대편 곡선에서 접선이 빙판과 겹쳐도 실제 출구는 안전하다.
    actors[0].get_transform.return_value = MAP.get_waypoint_xodr(10, 2, 45.).transform
    for _ in range(120):
        traffic.update(snap, 350)
    assert tm.set_path.call_args.args[1][0] == traffic.targets[0, 2]
    actors[0].apply_control.assert_not_called()
    actors[0].destroy.assert_not_called()
    traffic.close()
    assert tm.set_synchronous_mode.call_args_list == [call(True), call(False)]
    tm.shut_down.assert_called_once()
    for actor in actors:
        actor.destroy.assert_called_once()


def test_tm_partial_failure_cleans_spawned_actors(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    tm.set_path.side_effect = RuntimeError('test')
    with pytest.raises(RuntimeError, match='test'):
        bg.BackgroundTraffic(d)
    actors[0].destroy.assert_called_once()
    tm.shut_down.assert_called_once()


def test_traffic_off_does_not_create_tm(monkeypatch, tmp_path):
    d, tm, actors = fake_director(monkeypatch)
    b = d.b
    b.world, b.scenario, b.tracker, b.ego = d.world, {}, Mock(), Mock()
    b.get_parameter = lambda name: NS(value={'zone': '', 'background_traffic': False}[name])
    b.create_publisher, b.get_logger, b.sink = Mock(), Mock(), Mock()
    monkeypatch.setattr(director.Director, '_setup', lambda self: setattr(self, 'rng', None))
    monkeypatch.setattr(director, 'SignalCycles', Mock(return_value=NS(initial=[], release=Mock())))
    dc = director.Director(b, tmp_path, 0)
    assert dc.traffic is None and b.choices['traffic']['planned'] == 0
    b.client.get_trafficmanager.assert_not_called()
    dc.close()


def test_every_planned_exit_is_connected():
    from pbb_world.route_build import exit_waypoint
    points = MAP.generate_waypoints(2.)
    for current in bg.EXITS:
        end = max((w for w in points if bg.lane(w) == current),
                  key=lambda w: w.s if w.lane_id < 0 else -w.s)
        options = {bg.lane(exit_waypoint(w)): exit_waypoint(w) for w in end.next(2.5)}
        for track in range(3):
            for bypass in (True, False):
                for protect in (True, False):
                    turns = bg.next_lanes(current, track, bypass, protect)
                    assert len(turns) == 4 and turns[0] in options
                    after = options[turns[0]]
                    angle = (after.transform.rotation.yaw - end.transform.rotation.yaw + 180) % 360 - 180
                    if abs(angle) > 35:
                        outer = end.get_right_lane() if angle > 0 else end.get_left_lane()
                        assert (outer is None or outer.lane_type != carla.LaneType.Driving
                                or outer.lane_id * end.lane_id < 0), (current, turns, angle)
                    if angle > 35:
                        right = after.get_right_lane()
                        assert (right is None or right.lane_type != carla.LaneType.Driving
                                or right.lane_id * after.lane_id < 0), (current, turns, angle)


def test_unroutable_car_retained_in_view_and_removed_far_away(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    snap = NS(frame=9, find=lambda key: d.ego if key == 7 else actors[0] if key == 100 else None)
    tf = MAP.get_waypoint_xodr(10, -2, 45.).transform
    actors[0].get_transform.return_value = tf
    d.ego.get_transform = lambda: MAP.get_waypoint_xodr(10, -2, 25.).transform
    traffic.update(snap, 220)
    actors[0].destroy.assert_not_called()
    actors[0].apply_control.assert_not_called()
    d.ego.get_transform = lambda: MAP.get_waypoint_xodr(5, 2, 30.).transform
    traffic.update(snap, 560)
    actors[0].set_autopilot.assert_called_with(False, 12103)
    traffic.update(snap, 560)
    actors[0].destroy.assert_not_called()
    snap.frame += 1
    traffic.update(snap, 560)
    actors[0].destroy.assert_called_once()
    assert 100 not in traffic.active
    traffic.close()


def test_s4_seed_and_clearance(monkeypatch):
    assert 770 <= sum(bool(bg.s4_cars(seed)) for seed in range(1000)) <= 830
    assert not bg.s4_cars(9)
    assert bg.s4_cars(0) == bg.s4_cars(0)
    d, tm, actors = fake_director(monkeypatch)
    d.b.seed = 0
    traffic = bg.BackgroundTraffic(d)
    assert d.b.choices['s4_traffic']['enabled'] and d.b.choices['s4_traffic']['planned'] == 4
    snap = NS(find=lambda key: None)
    assert all(40 <= c['speed_kmh'] <= 50 for c in traffic.s4_pending)
    traffic.update(snap, d.s4['trigger_ego_s'] - .01)
    assert not traffic.s4_count
    traffic.update(snap, d.s4['trigger_ego_s'])
    assert traffic.s4_count == 3
    assert all(c['lane'] in (1, 2) and c['road'] == 1 for _, c in list(traffic.active.values())[-3:])
    traffic.update(snap, 714, -3.)
    assert traffic.s4_count == 3
    traffic.update(snap, 745, -2.79)
    assert traffic.s4_count == 3
    traffic.update(snap, 746, -2.9)
    traffic.update(snap, 750, -3.)
    assert traffic.s4_count == 4
    actor, side = list(traffic.active.values())[-1]
    assert (side['road'], side['lane']) == (4, 1)
    here = ROUTE['points'][746]
    assert 25 <= here['x'] - actor.get_transform().location.x <= 30
    assert 'road' not in d.b.choices['s4_traffic']['cars'][-1]
    assert tm.set_path.call_args.args[1][0] == traffic.targets[8, -1]
    traffic.close()
    d._log.assert_any_call('s4_traffic_end', enabled=True, count=4)


def test_path_keeps_straight_remainder_but_refreshes_forks_and_bypass(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    actor, car = actors[0], dict(track=0)
    tm.set_path.reset_mock()
    # 1→8은 계획한 직진. 같은 출구를 반복해서 보내지 않는다.
    for current in [(1, 2), (8, 2), (8, 2)]:
        assert traffic.guide(actor, car, current, 100)
    assert tm.set_path.call_count == 1
    # 4번 도로에는 분기가 있으므로 남은 경로가 있어도 보낸다.
    traffic.guide(actor, car, (4, -2), 100)
    assert tm.set_path.call_count == 2
    assert tm.set_path.call_args.args[1][:2] == [
        traffic.connectors[(4, -2), (13, -2)], traffic.targets[13, -2]]
    traffic.guide(actor, car, (2, 2), 429)
    assert tm.set_path.call_args.args[1][1] == traffic.targets[1, 2]
    traffic.guide(actor, car, (2, 2), 430)
    assert tm.set_path.call_args.args[1][1] == traffic.targets[11, -1]
    assert tm.set_path.call_count == 4
    traffic.close()


def test_change_lane_retries_only_after_twenty_ticks_per_actor(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.ticks = 100
    assert traffic.change_lane(actors[0], False)
    for tick in range(101, 120):
        d.ticks = tick
        assert not traffic.change_lane(actors[0], False)
    assert traffic.change_lane(actors[1], True)
    d.ticks = 120
    assert traffic.change_lane(actors[0], False)
    assert tm.force_lane_change.call_count == 3
    traffic.close()


def test_cleanup_removes_retiring_vehicle_without_extra_world_tick(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    snap = NS(frame=9, find=lambda key: d.ego if key == 7 else actors[0] if key == 100 else None)
    actors[0].get_transform.return_value = MAP.get_waypoint_xodr(10, -2, 45.).transform
    d.ego.get_transform = lambda: MAP.get_waypoint_xodr(5, 2, 30.).transform
    traffic.update(snap, 560)
    actors[0].destroy.assert_not_called()
    traffic.close()
    actors[0].destroy.assert_called_once()
    assert actors[0].set_autopilot.call_count == 2
    d.world.tick.assert_not_called()


def test_v50_central_traffic_avoids_blocked_turn():
    for track in range(3):
        for bypass in (True, False):
            turns = bg.next_lanes((20, -2), track, bypass)
            assert turns[:2] == [(21, -2), (2, 2)]
            assert (9, 1) not in turns
            if bypass or track == 1:
                assert turns[2:] == [(11, -1), (12, -1)]
            else:
                assert turns[2:] == [(1, 2), (8, 2)]
    assert all((9, 1) not in bg.next_lanes(current, 1) for current in bg.EXITS)


def test_late_turn_uses_straight_exit_and_never_changes_at_stop_line(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    snap = NS(frame=1, find=lambda key: actors[0] if key == 100 else None)
    for key, s, expected in [((6, -1), 80., (7, -1)), ((6, -2), 81., (7, -2)),
                             ((5, -1), 100., (6, -1)),
                             ((20, 4), 6., (19, 4)), ((2, 1), 8., (1, 1)), ((2, 2), 3., (1, 2))]:
        d.ticks += 30
        actors[0].get_transform.return_value = MAP.get_waypoint_xodr(*key, s).transform
        traffic.update(snap, 460.)
        assert traffic.last_path[100][1][0] == expected
        tm.force_lane_change.assert_not_called()
    assert not any((13, 1) in bg.next_lanes(key, 0) for key in bg.EXITS)
    traffic.close()


def test_right_turn_set_path_uses_outer_connector_and_exit(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    for start, via, end in [((18, 5), (823, 1), (6, -2)), ((21, -2), (579, -1), (2, 2)),
                            ((4, -2), (476, -1), (13, -2)), ((22, 2), (41, 1), (7, -2))]:
        tm.set_path.reset_mock()
        assert traffic.guide(actors[0], dict(track=0), start, 350.)
        tm.set_path.assert_called_once()
        mid, out = map(MAP.get_waypoint, tm.set_path.call_args.args[1][:2])
        assert mid.is_junction and bg.lane(mid) == via
        assert not out.is_junction and bg.lane(out) == end
        assert bg.lane(bg.exit_waypoint(mid)) == end
    traffic.close()


def test_468_keeps_announced_outer_turn_when_walk_protection_ends(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    actor, car = actors[0], dict(track=0)
    # i3_a의 접근 순서. 8번 도로에 들어올 때 자차가 600m를 넘는다.
    for current, ego_s in [((1, 2), 548.8), ((8, 2), 602.2), ((4, -2), 618.7)]:
        assert traffic.guide(actor, car, current, ego_s)
        assert (13, -2) in traffic.last_path[actor.id][1]
    mid, out = map(MAP.get_waypoint, tm.set_path.call_args.args[1][:2])
    assert mid.junction_id == 468 and bg.lane(mid) == (476, -1)
    assert bg.lane(mid.next(4.)[0]) == bg.lane(out) == (13, -2)
    # 이후 분기는 평소대로 선택한다. 우회전을 예고하지 않은 차도 그대로 직진한다.
    assert traffic.last_path[actor.id][1][2] == (9, -1)
    assert traffic.guide(actors[1], car, (4, -2), 620.)
    assert traffic.last_path[actors[1].id][1][0] == (5, -2)
    traffic.close()


@pytest.mark.parametrize('first,threshold,approach,entry', [
    (547., 600., 613., 629.),  # n7_c 차 96
    (558., 601., 657., 679.),  # k5_a 차 87
])
def test_468_maintains_outer_connector_while_still_on_road_one(
        monkeypatch, first, threshold, approach, entry):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    actor, car = actors[0], dict(track=0)
    for current, ego_s in [((1, 2), first), ((1, 2), threshold), ((8, 2), approach), ((4, -2), entry)]:
        assert traffic.guide(actor, car, current, ego_s)
        path = list(map(MAP.get_waypoint, tm.set_path.call_args.args[1]))
        via, = [w for w in path if w.junction_id == 468]
        assert bg.lane(via) == (476, -1)
        assert bg.lane(bg.exit_waypoint(via)) == bg.lane(path[path.index(via)+1]) == (13, -2)
    assert traffic.last_path[actor.id][1][:3] == [(13, -2), (12, 1), (9, -1)]
    traffic.signal(actor, via, via.transform.location, entry, 7., 0.)
    assert traffic.lamps.sent[actor.id] & 48 == carla.VehicleLightState.RightBlinker
    assert traffic.guide(actors[1], car, (1, 2), threshold)
    assert traffic.last_path[actors[1].id][1][:3] == [(8, 2), (4, -2), (5, -2)]
    traffic.close()


def test_same_direction_spacing_ice_turn_and_walk_clearance(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.b.seed = 0
    traffic = bg.BackgroundTraffic(d)
    assert bg.same_direction_cars(0) == d.b.choices['same_direction']
    assert bg.same_direction_cars(0) != bg.same_direction_cars(1)
    snap = NS(find=lambda _: None)
    for plan in list(traffic.same_pending):
        s = plan['trigger']
        if plan['zone'] == 'S4':
            d.walker_state = 'cleared'
            traffic.add_same_direction(snap, s)
            assert plan in traffic.same_pending
            d.walker_state = 'done'
        traffic.add_same_direction(snap, s)
        assert plan not in traffic.same_pending
        actor, car = list(traffic.active.values())[-1]
        assert car['role'] == 'same_direction' and 42 <= car['speed_kmh'] <= 48
        assert car['route_s'] > 252 + 10
        key = car['road'], car['lane']
        if key == (7, 1) or car['route_s'] > s:
            actor.set_target_velocity.assert_not_called()
        else:
            actor.set_target_velocity.assert_called_once()
        if car['route_s'] < 557:
            assert key in ((10, -1), (7, 1), (6, 1))
            assert (18, -2) in bg.next_lanes(key, car['track'])
        else:
            assert key == (5, 1) and car['route_s'] > 557 + 8
        tm.auto_lane_change.assert_any_call(actor, False)
    traffic.close()


def test_same_direction_skips_occupied_slot_and_yields_for_crossing(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    first = traffic.same_pending[0]
    point = ROUTE['points'][first['route_s']]
    actors[0].get_transform.return_value = MAP.get_waypoint(
        carla.Location(x=point['x'], y=-point['y'])).get_left_lane().transform
    snap = NS(frame=1, find=lambda key: actors[0] if key == 100 else None)
    n = len(actors)
    traffic.add_same_direction(snap, first['trigger'])
    assert first in traffic.same_pending and len(actors) == n
    traffic.add_same_direction(snap, first['trigger'] + 13)
    assert first not in traffic.same_pending and len(actors) == n
    actors[0].get_transform.return_value = MAP.get_waypoint_xodr(5, -2, 50.).transform
    traffic.rear = None
    traffic.update(snap, 545.)  # 출발 정지 해제
    tm.set_desired_speed.reset_mock()
    for d.walker_state in ('ready', 'walking', 'in_lane', 'cleared', 'done'):
        traffic.update(snap, 545.)
    assert tm.set_desired_speed.call_args_list == [
        call(actors[0], 0.), call(actors[0], float(traffic.active[100][1]['speed_kmh']))]
    traffic.close()


def actual_ice():
    c = json.loads((ROOT / 'config/scenario.json').read_text())['S2_ice']
    return friction_box(Mock(), RouteTracker(ROUTE['points']), c['s_start'], c['s_end'], c['friction'])[1]


def test_s2_join_window_ends_before_ego_reaches_ice():
    ice = json.loads((ROOT / 'config/scenario.json').read_text())['S2_ice']
    geom = actual_ice()
    for seed in range(100):
        plan, = [c for c in bg.same_direction_cars(seed) if c['zone'] == 'S2']
        assert (plan['trigger'], plan['route_s']) == (196, 266)
        assert 42 <= plan['speed_kmh'] <= 48
    assert plan['trigger'] + 12 < ice['s_start']
    for p in ROUTE['points'][plan['trigger']:plan['trigger'] + 13]:
        assert bg.ice_distance(geom, carla.Location(x=p['x'], y=-p['y'])) > bg.EGO_RADIUS


def ice_pose(geom, offset):
    x, y, yaw, _, _ = geom
    return carla.Transform(carla.Location(x=x + offset * math.cos(yaw),
                                          y=-y - offset * math.sin(yaw)))


def test_ice_delays_all_join_paths_until_rear_clears_and_keeps_removal(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.b.seed, d.ice_geom, d.ice_inside = 0, actual_ice(), False
    traffic = bg.BackgroundTraffic(d)
    # 같은 틱에 뒤차, 같은 방향 차, S4 양쪽 차량을 모두 합류 가능하게 한다.
    traffic.same_pending = [dict(traffic.same_pending[0], trigger=746)]
    traffic.spawn = Mock(wraps=traffic.spawn)
    retiring = actors[0]
    traffic.active.pop(retiring.id)
    traffic.retiring[retiring.id] = (retiring, 1)
    ego = Mock()
    snap = NS(frame=2, find={d.ego.id: ego}.get)
    half = d.ice_geom[3]
    for offset in (-half - 2.4, 0., half + 2.4):
        ego.get_transform.return_value = ice_pose(d.ice_geom, offset)
        traffic.update(snap, 746., -3.)
        traffic.spawn.assert_not_called()
        assert traffic.rear and len(traffic.same_pending) == 1 and len(traffic.s4_pending) == 4
    retiring.destroy.assert_called_once()
    d._log.assert_any_call('background_unroutable_removed', actor_id=retiring.id,
                           ice_overlap=True, ego_s=746.)
    ego.get_transform.return_value = ice_pose(d.ice_geom, half + 3.)
    traffic.update(snap, 747., -3.)
    assert traffic.spawn.call_count == 6
    assert not traffic.rear and not traffic.same_pending and not traffic.s4_pending
    traffic.update(snap, 748., -3.)
    assert traffic.spawn.call_count == 6
    traffic.close()


def test_ice_does_not_reopen_expired_same_direction_window(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.ice_geom = actual_ice()
    traffic = bg.BackgroundTraffic(d)
    traffic.rear = None
    traffic.spawn = Mock()
    snap = NS(find={d.ego.id: d.ego}.get)
    plan = traffic.same_pending[0]
    d.ego.get_transform = lambda: ice_pose(d.ice_geom, 0.)
    traffic.update(snap, plan['trigger'])
    assert plan in traffic.same_pending
    d.ego.get_transform = lambda: ice_pose(d.ice_geom, d.ice_geom[3] + 3.)
    traffic.update(snap, plan['trigger'] + 13)
    assert plan not in traffic.same_pending
    traffic.spawn.assert_not_called()
    traffic.close()


def test_start_inside_ice_also_defers_initial_background(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.start_s, d.ice_geom = 230., actual_ice()
    d.ego.get_transform = lambda: ice_pose(d.ice_geom, 0.)
    traffic = bg.BackgroundTraffic(d)
    snap = NS(find={d.ego.id: d.ego}.get)
    traffic.update(snap, 230.)
    d.world.try_spawn_actor.assert_not_called()
    planned = d.b.choices['traffic']['planned']
    assert len(traffic.initial_pending) == planned > 0
    d.ego.get_transform = lambda: ice_pose(d.ice_geom, d.ice_geom[3] + 3.)
    traffic.update(snap, 256.)
    assert len(actors) == planned and not traffic.initial_pending
    traffic.close()


def test_ice_footprint_all_approaches_and_initial_routes():
    from pbb_world.evaluate import box_corners, box_gap

    ice = actual_ice()
    box = box_corners(*ice[:3], 2*ice[3], 2*ice[4])
    # 실제 상자를 기준으로 네 차로를 독립적으로 훑는다. 10/1은 중심만 보면 놓친다.
    for lid in (-2, -1, 1, 2):
        poses = [MAP.get_waypoint_xodr(10, lid, i/4).transform for i in range(1, 481)]
        center = min(bg.ice_distance(ice, tf.location) for tf in poses)
        gap = min(box_gap(box, box_corners(tf.location.x, -tf.location.y,
                                           -math.radians(tf.rotation.yaw), 4.80, 2.17)) for tf in poses)
        if lid == 2:
            assert center > bg.CLEARANCE and gap > 2.5
        else:
            assert gap == 0
            if lid == 1:
                assert 0 < center < .3
    for path in bg.circuits(MAP) + [bg.trace(MAP.get_waypoint_xodr(1, -1, 71.), bg.TURN)]:
        assert min(bg.ice_distance(ice, w.transform.location) for w in path) > bg.CLEARANCE
    for plan in bg.same_direction_cars(0):
        p = ROUTE['points'][plan['route_s']]
        w = MAP.get_waypoint(carla.Location(x=p['x'], y=-p['y'])).get_left_lane()
        assert bg.ice_distance(ice, w.transform.location) > bg.CLEARANCE


@pytest.mark.parametrize('seed', [26, 1254113650, 1523270494, 15, 1879015936])
def test_ice_wrong_exit_retries_after_junction_and_never_plans_inner_curve(monkeypatch, seed):
    d, tm, actors = fake_director(monkeypatch)
    d.b.seed = seed
    d.ice_geom = actual_ice()
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    actor = actors[0]
    snap = NS(frame=1, find=lambda key: actor if key == actor.id else None)
    # 실제 719 안쪽 출구 → 6에서 변경 거부 → 23 직진 → 7에서 재시도 → 바깥 차로
    for road, lid, s, change in [(6, -1, 3., True), (6, -1, 80., False), (89, -1, 7., False),
                                 (7, -1, 2., True), (17, 2, 10., False), (10, 2, 35., False),
                                 (0, 2, 10., False)]:
        d.ticks += 30
        actor.get_transform.return_value = MAP.get_waypoint_xodr(road, lid, s).transform
        tm.force_lane_change.reset_mock()
        traffic.update(snap, 0.)
        assert (10, 1) not in traffic.last_path[actor.id][1]
        if change:
            tm.force_lane_change.assert_called_once_with(actor, True)
        else:
            tm.force_lane_change.assert_not_called()
        if road == 10:
            tm.set_desired_speed.assert_called_with(actor, 30.)
    tm.set_desired_speed.assert_called_with(actor, float(traffic.active[actor.id][1]['speed_kmh']))
    actor.apply_control.assert_not_called()
    actor.destroy.assert_not_called()
    traffic.close()


@pytest.mark.parametrize('start,goal,speed', [
    ((1, -2, 76.5), (1, -1), 5.), ((17, 1, 11.), (10, 2), 42/3.6),
    ((10, 1, 119.), (10, 2), 50/3.6)])
@pytest.mark.parametrize('wheelbase,steer', [(2.45, 1.1), (2.9, 1.22)])
def test_ice_tm_refusal_follows_continuous_curve_and_returns_to_tm(
        monkeypatch, start, goal, speed, wheelbase, steer):
    d, tm, actors = fake_director(monkeypatch)
    d.ice_geom = actual_ice()
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    actor = actors[0]
    tf = MAP.get_waypoint_xodr(*start).transform
    actor.get_transform.return_value = tf
    snap = NS(frame=1, find=lambda key: actor if key == actor.id else None)
    traffic.update(snap, 0.)
    actor.set_autopilot.assert_called_with(False, traffic.port)
    assert actor.id in traffic.merging
    # TM은 끝까지 차로 변경을 해 주지 않는다. 조향·가감속만으로 20Hz 자전거 모형을 전진시킨다.
    for _ in range(130):
        d.ticks += 1
        actor.get_velocity.return_value = tf.get_forward_vector() * speed
        traffic.update(snap, 0.)
        w = MAP.get_waypoint(tf.location)
        assert not w.is_junction and bg.ice_distance(d.ice_geom, tf.location) > bg.CLEARANCE
        if actor.id not in traffic.merging:
            break
        control = actor.apply_control.call_args.args[0]
        speed += .05 * (4.5*control.throttle - 9*control.brake - .3)
        assert speed > 0
        yaw = math.radians(tf.rotation.yaw) + speed * math.tan(control.steer * steer) * .05 / wheelbase
        tf.rotation.yaw = math.degrees(yaw)
        tf.location.x += speed * math.cos(yaw) * .05
        tf.location.y += speed * math.sin(yaw) * .05
    assert actor.id not in traffic.merging and bg.lane(w) == goal
    assert tf.location.distance(w.transform.location) < .8
    assert w.s < 90 if goal == (1, -1) else w.s > 85
    actor.set_autopilot.assert_called_with(True, traffic.port)
    assert traffic.last_path[actor.id][1][0] == ((2, -1) if goal == (1, -1) else (0, 2))
    actor.destroy.assert_not_called()
    actor.set_transform.assert_not_called()
    traffic.close()


def test_ice_inner_exit_with_occupied_outer_lane_and_last_tick_change(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.ice_geom = actual_ice()
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    actor, other = actors[:2]
    snap = NS(frame=1, find={a.id: a for a in (actor, other)}.get)
    # 22/2에서 안쪽 연결차로 33/1을 탔다. 바로 옆 차량이 있을 때는 강제로 밀어 넣지 않는다.
    for road, lid, s in [(33, 1, 12.), (7, -1, 1.), (17, 1, 12.)]:
        w = MAP.get_waypoint_xodr(road, lid, s)
        actor.get_transform.return_value = w.transform
        if not w.is_junction:
            other.get_transform.return_value = w.get_right_lane().transform
        traffic.update(snap, 0.)
        d.ticks += 5
    assert call(actor, True) not in tm.force_lane_change.call_args_list
    actor.get_velocity.return_value = w.transform.get_forward_vector() * 9.
    traffic.update(snap, 0.)
    assert traffic.merging[actor.id].follow is None
    assert actor.apply_control.call_args.args[0].brake > 0.
    # 양보 중 옆차가 지나가면 직접 조향을 시작한다.
    other.get_transform.return_value = w.get_right_lane().next(25.)[0].transform
    traffic.update(snap, 0.)
    assert traffic.merging[actor.id].follow is not None
    assert actor.apply_control.call_args.args[0].steer > 0.
    # TM 해제 직후 이미 이동이 끝난 차는 한 번 더 옆 차로로 보내지 않는다.
    merge = bg.IceMerge(w)
    actor.apply_control.reset_mock()
    assert merge.drive(actor, actor, w.get_right_lane(), [], carla)
    actor.apply_control.assert_not_called()
    traffic.close()


def test_ice_merge_checks_ego_before_and_during_steering(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    d.ice_geom = actual_ice()
    traffic = bg.BackgroundTraffic(d)
    d.ticks += 40  # 출발 예고 후의 주행 상태
    actor = actors[0]
    w = MAP.get_waypoint_xodr(1, -2, 72.)
    actor.get_transform.return_value = w.transform
    actor.get_velocity.return_value = w.transform.get_forward_vector() * 5.
    left = w.get_left_lane()
    ego = Mock(id=d.ego.id)
    ego.get_transform.return_value = left.previous(24.)[0].transform
    ego.get_velocity.return_value = left.transform.get_forward_vector() * 12.
    snap = NS(frame=1, find={actor.id: actor, ego.id: ego}.get)
    traffic.update(snap, 0.)
    tm.force_lane_change.assert_not_called()
    merge = traffic.merging[actor.id]
    # 자차가 충분히 멀어져 조향을 시작했다가, 다시 접근하면 초기에 변경을 중단한다.
    ego.get_transform.return_value = left.previous(32.)[0].transform
    ego.get_velocity.return_value = left.transform.get_forward_vector() * 5.
    d.ticks += 1
    traffic.update(snap, 0.)
    assert merge.follow is not None
    ego.get_transform.return_value = left.previous(10.)[0].transform
    ego.get_velocity.return_value = left.transform.get_forward_vector() * 10.
    d.ticks += 1
    traffic.update(snap, 0.)
    assert merge.follow is None
    assert actor.apply_control.call_args.args[0].brake > 0.
    actor.destroy.assert_not_called()
    actor.set_transform.assert_not_called()
    traffic.close()


def test_first_left_blinker_before_start_and_until_centered(monkeypatch):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    lead, side = actors[:2]
    L = carla.VehicleLightState
    night = L.Position | L.LowBeam
    snap = NS(frame=1, find=lambda key: lead if key == lead.id else None)
    for actor in actors:
        tm.update_vehicle_lights.assert_any_call(actor, False)
    for actor in (lead, side):
        tm.set_desired_speed.assert_any_call(actor, 0.)
    lead.set_light_state.assert_called_with(L(night | L.LeftBlinker))
    side.set_light_state.assert_called_with(L(night))
    for _ in range(7):
        d.ticks += 5
        traffic.update(snap, 0.)
        tm.force_lane_change.assert_not_called()
    d.ticks += 5
    traffic.update(snap, 0.)
    tm.force_lane_change.assert_called_once_with(lead, False)
    w = MAP.get_waypoint_xodr(1, -1, 81.)
    tf = w.transform
    tf.location += tf.get_right_vector()
    lead.get_transform.return_value = tf
    d.ticks += 5
    traffic.update(snap, 0.)
    lead.set_light_state.assert_called_with(L(night | L.LeftBlinker))
    lead.get_transform.return_value = w.transform
    d.ticks += 5
    traffic.update(snap, 0.)
    lead.set_light_state.assert_called_with(L(night))
    traffic.close()


@pytest.mark.parametrize('approach,entry,merge,goal,right', [
    ((736, -1, 10.), (6, -1, 2.), (17, 1, 11.), (10, 2, 102.), True),
    ((89, -1, 10.), (7, -1, 2.), (17, 1, 11.), (10, 2, 102.), True),
])
def test_right_announcement_tm_and_direct_merge(monkeypatch, approach, entry, merge, goal, right):
    d, tm, actors = fake_director(monkeypatch)
    d.ice_geom = actual_ice()
    d.weather_now = {'sun_altitude_angle': 30.}
    traffic = bg.BackgroundTraffic(d)
    actor = actors[0]
    snap = NS(frame=1, find=lambda key: actor if key == actor.id else None)
    for key in (approach, entry, merge):
        actor.get_transform.return_value = MAP.get_waypoint_xodr(*key).transform
        d.ticks += 40
        traffic.update(snap, 0.)
        actor.set_light_state.assert_called_with(carla.VehicleLightState.RightBlinker)
    tm.force_lane_change.assert_called_once_with(actor, right)
    assert actor.id in traffic.merging
    actor.get_transform.return_value = MAP.get_waypoint_xodr(*goal).transform
    d.ticks += 1
    traffic.update(snap, 0.)
    assert actor.id not in traffic.merging
    actor.set_light_state.assert_called_with(carla.VehicleLightState.NONE)
    traffic.close()


@pytest.mark.parametrize('approach,via,exit_lane,bit', [
    ((4, -2), (515, -2), (13, -2), carla.VehicleLightState.RightBlinker),
    ((2, -1), (566, -1), (21, 5), carla.VehicleLightState.LeftBlinker),
    ((16, 2), (466, 2), (19, 5), carla.VehicleLightState.RightBlinker),
])
def test_turn_uses_tm_plan_across_overlapping_junction_lanes(monkeypatch, approach, via, exit_lane, bit):
    d, tm, actors = fake_director(monkeypatch)
    traffic = bg.BackgroundTraffic(d)
    actor = actors[0]
    traffic.guide(actor, dict(track=0), approach, 350.)
    assert exit_lane in traffic.last_path[actor.id][1]
    w = MAP.get_waypoint_xodr(*via, 3.)
    assert w.is_junction
    traffic.signal(actor, w, w.transform.location, 350., 7., 0.)
    assert traffic.lamps.sent[actor.id] & 48 == bit
    traffic.close()
