"""Town10HD 배경 교통. 지도 위에서 경로와 배치를 먼저 정하고 TM에 넘긴다."""
import math
import random

from .carla_server import port_free
from .ice_traffic import CLEARANCE, ICE_INNER, ICE_OUTER, IceMerge, ice_distance, tm_gap
from .props import PARKED_TYPES
from .redlight import EGO_FRONT, EGO_SIZE
from .route_build import exit_waypoint
from .vehicle_lights import VehicleLamps, lane_change
from .world_setup import destroy_actors

# 자차가 비스듬히 들어와도 앞뒤 모서리가 마찰 상자를 벗어난 뒤에만 생성한다.
EGO_RADIUS = math.hypot(EGO_FRONT, EGO_SIZE[1] / 2)

# (도로 번호, 차로 번호). 외곽 반대편, 중앙 블록, 서쪽 블록을 각각 순환한다.
OUTER = [(1, 2), (8, 2), (4, -2), (5, -2), (18, -2), (19, -2), (20, -2), (21, -2), (2, 2)]
# 20→848→9의 짧은 우회전에서 맞은편으로 벗어나 뒤차까지 막은 사례가 있다.
# 중앙 순환도 20에서 직진한 뒤 2→11을 거쳐 12로 돌아온다.
CENTER = [(12, -1), (14, -2), (20, -2), (21, -2), (2, 2), (11, -1)]
WEST = [(6, -2), (22, -2), (16, 2), (15, 2), (19, 5), (18, 5)]
# 첫 신호 전 왼쪽 차로에서 좌회전 후 서쪽 순환로에 합류
TURN = [(1, -1), (2, -1), (21, 5), (20, 5), (19, 5), (18, 5), (6, -2)]


def lane(w):
    return w.road_id, w.lane_id


def trace(start, lanes):
    """2m 간격. 분기에서는 연결 도로를 지나 도착할 차로까지 확인한다."""
    w = start
    path = []
    i = 0
    for _ in range(800):
        if not w.is_junction and lane(w) != lanes[i]:
            i += 1
            if lane(w) != lanes[i]:
                raise ValueError(f'배경 경로 차로 불일치 {lane(w)} / {lanes[i]}')
            if i == len(lanes) - 1:
                return path
        path.append(w)
        choices = w.next(2.)
        if len(choices) > 1:
            choices = [n for n in choices if lane(exit_waypoint(n)) == lanes[i + 1]]
        if not choices:
            raise ValueError(f'배경 경로 연결 없음 {lanes[i:i+2]}')
        w = choices[0]
    raise ValueError('배경 경로 순환 실패')


def circuits(road_map):
    points = road_map.generate_waypoints(2.)
    paths = []
    for lanes in (OUTER, CENTER, WEST):
        start = min((w for w in points if lane(w) == lanes[0]),
                    key=lambda w: w.s if w.lane_id < 0 else -w.s)
        paths.append(trace(start, lanes + lanes[:1]))
    return paths


class SceneAreas:
    """장면 차로 주변 금지 범위. 좌표는 CARLA 기준이며 반대편 통행은 허용한다."""

    def __init__(self, route, ice_geom=None):
        self.ice = ice_geom
        self.cells = {}
        for p in route['points']:
            s = p['s']
            if 190 <= s <= 477 or 516 <= s <= 645 or 680 <= s:
                x, y = p['x'], -p['y']
                for i in range(math.floor((x-6)/10), math.floor((x+6)/10)+1):
                    for j in range(math.floor((y-6)/10), math.floor((y+6)/10)+1):
                        self.cells.setdefault((i, j), []).append((x, y))

    def contains(self, x, y):
        if self.ice is not None:
            bx, by, yaw, hx, hy = self.ice
            dx, dy = x - bx, -y - by
            if (abs(math.cos(yaw)*dx + math.sin(yaw)*dy) <= hx + 3 and
                    abs(-math.sin(yaw)*dx + math.cos(yaw)*dy) <= hy + 3):
                return True
        points = self.cells.get((math.floor(x/10), math.floor(y/10)), ())
        return any((x-a)**2 + (y-b)**2 <= 36 for a, b in points)


def layout(road_map, route, seed, start_s):
    """실행 번호만으로 대수·차종·경로·속도를 정한다. 등록 전에는 액터를 만들지 않는다."""
    rng = random.Random(seed)
    count = rng.randint(20, 26)
    tracks = circuits(road_map)
    areas = SceneAreas(route)
    ego = route['points'][round(start_s)]
    occupied = [(ego['x'], -ego['y'])]
    cars = []

    def add(w, role, track, index):
        p = w.transform.location
        if areas.contains(p.x, p.y):
            return False
        cars.append(dict(role=role, road=w.road_id, lane=w.lane_id, s=w.s,
                         type=rng.choice(PARKED_TYPES), speed_kmh=rng.randint(40, 50),
                         track=track, index=index))
        occupied.append((p.x, p.y))
        return True

    if start_s == 0:
        # 자차는 도로 1의 s=40에서 시작. 뒤차는 자차가 전진한 뒤 충분한 간격을 두고 합류.
        for role, lid, lo, hi in [('lead', -2, 71, 72), ('side', -1, 51, 52), ('rear', -1, 38, 40)]:
            w = road_map.get_waypoint_xodr(1, lid, rng.uniform(lo, hi))
            if not add(w, role, 2, 0):
                raise ValueError('장면과 겹친 배경 차량 ' + role)
            if role in ('lead', 'side'):
                cars[-1]['speed_kmh'] = max(47, cars[-1]['speed_kmh'])

    # 횡단 보행자가 건너가는 반대편도 포함해 5번 도로에는 초기 배치하지 않는다.
    candidates = [(k, i, w) for k, path in enumerate(tracks) for i, w in enumerate(path)
                  if not w.is_junction and w.road_id != 5]
    rng.shuffle(candidates)
    for role, key in [('opposite', (1, 2)), ('cross', (21, -2)), ('flow', None)]:
        for k, i, w in candidates:
            if key and lane(w) != key:
                continue
            p = w.transform.location
            if any(math.hypot(x-p.x, y-p.y) < 16 for x, y in occupied):
                continue
            if add(w, role, k, i) and (key or len(cars) == count):
                break
    return cars, tracks


# 긴 set_path를 한 번 주면 분기에서 다른 길로 빠지는 경우가 있다.
# 실제 차로마다 다음 교차로를 지난 출구를 지정한다. 우회로도 같은 표로 순환로에 잇는다.
EXITS = {}
for sequence in (OUTER + OUTER[:1], CENTER + CENTER[:1], WEST + WEST[:1], TURN,
                 # 안쪽 차로에 들어온 경우 2→11, 5→18, 6→22 우회전을 따라가지 않는다.
                 [(6, -1), (7, -1), (17, 1), (10, 1), (0, 1), (3, 1), (2, 1),
                  (1, 1), (8, 1), (4, -1), (5, -1), (6, -1)],
                 [(18, -1), (19, -1), (15, -2), (16, -2), (22, 2),
                  (7, -2), (17, 2), (10, 2), (0, 2), (3, 2), (21, 5)],
                 # 13/1은 안쪽에서 우회전만 가능하다. 상류 20/4에서 14/1에 진입하지 않는다.
                 [(21, 4), (20, 4), (19, 4), (18, 4), (5, 1), (4, 1), (8, -1), (1, -1)],
                 [(10, -1), (17, -1), (7, 1), (6, 1), (18, -2)],
                 [(14, 2), (13, 2), (5, -2)],
                 [(13, -1), (14, -1), (15, -1), (16, -1), (22, 1), (6, 1)],
                 [(9, 1), (12, -1)], [(12, 1), (9, -1), (21, -2)],
                 [(11, 1), (1, 2)], [(13, -2), (12, 1)]):
    EXITS.update(zip(sequence, sequence[1:]))


def next_lanes(current, track, bypass=False, protect_walk=False, keep_468=False):
    """현재 차로부터 다음 네 도로. 외곽과 중앙의 공용 구간과 S4 우회로를 반영한다."""
    if current == (1, -2):
        # 왼쪽으로 실제 옮긴 뒤에만 좌회전을 지시한다.
        return [(2, -2)]
    result = []
    for _ in range(4):
        if current == (4, -2) and (protect_walk or keep_468):
            # 건너편 차로도 횡단 경로다. 5번 도로에 들어가기 전 안쪽 블록으로 보낸다.
            current = (13, -2)
        elif current == (12, 1) and protect_walk:
            current = (11, 1)
        elif current == (2, 2):
            current = (11, -1) if track == 1 or bypass else (1, 2)
        else:
            current = EXITS.get(current)
        if current is None:
            break
        result.append(current)
    return result


def same_direction_cars(seed):
    """(장면, 자차 진행도, 합류 위치). 앞은 굽은 길 너머, 뒤는 왼쪽 차로에만 합류한다."""
    rng = random.Random(f'{seed}:same_direction')
    return [dict(role='same_direction', zone=zone, trigger=trigger, route_s=position,
                 type=rng.choice(PARKED_TYPES), speed_kmh=rng.randint(42, 48), track=0)
            for zone, trigger, position in [
                ('S2', 196, 266), ('S3', 291, 264), ('S3', 324, 280),
                ('S3', 353, 313), ('S3', 394, 343),
                ('S5', 437, 403), ('S5', 478, 440), ('S5', 520, 577),
                ('S4', 600, 566)]]


def s4_cars(seed):
    """다른 장면의 난수 순서와 독립적으로 80%를 고른다."""
    rng = random.Random(f'{seed}:S4')
    if rng.random() >= .8:
        return []
    # 반대편 3대. 왼쪽 옆 차로 뒤차는 갓길로 비킨 뒤에만 합류한다.
    cars = [dict(role='s4_opposite', road=1, lane=lid, s=rng.uniform(lo, hi), type=rng.choice(PARKED_TYPES),
                 speed_kmh=rng.randint(40, 50), track=0)
            for lid, lo, hi in [(2, 24, 30), (1, 56, 62), (2, 88, 94)]]
    cars.append(dict(role='s4_side', behind_m=rng.randint(26, 29), type=rng.choice(PARKED_TYPES),
                     speed_kmh=rng.randint(40, 50), track=0))
    return cars


class BackgroundTraffic:
    def __init__(self, director):
        self.d = director
        self.road_map = director.world.get_map()
        bridge = director.b
        self.tm = None
        self.log = bridge.sync_log
        self.last_change = {}
        self.lamps = VehicleLamps(director.carla)
        self.start_wait = {}
        self.straight_only = set()
        self.yielding = set()
        self.retiring = {}
        self.active = {}
        self.initial_pending = []
        self.rear = None
        self.last_path = {}
        self.areas = SceneAreas(bridge.route, getattr(director, 'ice_geom', None))
        self.merging = {}
        self.slow_curve = set()
        cars, _ = layout(self.road_map, bridge.route, bridge.seed, director.start_s)
        self.targets = {}
        self.connectors = {}
        self.forks = set()
        for w in self.road_map.generate_waypoints(2.):
            if not w.is_junction:
                self.targets.setdefault(lane(w), []).append(w)
        for key, points in self.targets.items():
            points.sort(key=lambda w: w.s if w.lane_id < 0 else -w.s)
            branches = points[-1].next(2.5)
            self.lamps.register(key, points, branches)
            if len(branches) > 1:
                self.forks.add(key)
                # 같은 도로로 빠지는 두 분기(예: 21→2)는 출구만으로 TM이 차로를 혼동한다.
                for branch in branches:
                    dest = exit_waypoint(branch)
                    if dest is not None and branch.is_junction:
                        # 468은 두 우회전이 충분히 벌어진 출구 쪽에서 476을 지정한다.
                        if key == (4, -2) and lane(dest) == (13, -2):
                            mid = dest.previous(4.)[0]
                        else:
                            mid = branch.next(15.)[0]
                        if mid.is_junction:
                            self.connectors[key, lane(dest)] = mid.transform.location
            self.targets[key] = points[min(4, len(points) // 2)].transform.location
        self.s4_pending = s4_cars(bridge.seed) if director.enabled('S4') else []
        self.s4_count = 0
        self.s4_enabled = bool(self.s4_pending)
        self.same_pending = [c for c in same_direction_cars(bridge.seed)
                             if director.enabled(c['zone']) and c['trigger'] >= director.start_s
                             and (c['zone'] != 'S4' or self.s4_enabled)]
        bridge.choices['same_direction'] = list(self.same_pending)
        bridge.choices['s4_traffic'] = dict(enabled=self.s4_enabled, planned=len(self.s4_pending),
                                           cars=list(self.s4_pending))
        # 전용 서버의 RPC·스트리밍 포트와 기본 TM 포트를 피한다.
        rpc = bridge.get_parameter('port').value
        base = 10000 + rpc % 4000
        port = next((p for p in range(base, base + 30, 3)
                     if abs(p - rpc) > 2 and port_free(p)), None)
        if port is None:
            raise RuntimeError('배경 교통용 빈 포트 없음')
        self.port = port
        try:
            self.tm = bridge.client.get_trafficmanager(port)
            self.tm.set_synchronous_mode(True)
            self.tm.set_random_device_seed(bridge.seed)
            on_ice = self.ego_on_ice()
            for car in cars:
                if car['role'] == 'rear':
                    self.rear = car
                elif on_ice:
                    self.initial_pending.append(car)
                else:
                    self.spawn(car)
            bridge.choices['traffic'] = dict(seed=bridge.seed, port=port, planned=len(cars),
                                             initial=len(self.active), cars=cars)
            director._log('background_started', seed=bridge.seed, count=len(self.active), port=port)
        except BaseException:
            self.close()
            raise

    def ego_on_ice(self, snap=None):
        # Director의 ice_inside는 교통 갱신 뒤에 바뀐다. 진입 첫 틱도 현재 위치로 검사한다.
        if self.areas.ice is None:
            return False
        ego = snap.find(self.d.ego.id) if snap is not None else None
        location = (ego if ego is not None else self.d.ego).get_transform().location
        return ice_distance(self.areas.ice, location) <= EGO_RADIUS

    def spawn(self, car):
        w = self.road_map.get_waypoint_xodr(car['road'], car['lane'], car['s'])
        tf = w.transform
        if self.areas.ice and ice_distance(self.areas.ice, tf.location) < CLEARANCE:
            return False
        tf.location.z += .35
        bp = self.d.world.get_blueprint_library().find(car['type'])
        bp.set_attribute('role_name', 'background')
        actor = self.d.world.try_spawn_actor(bp, tf)
        if actor is None:
            self.d._log('background_spawn_failed', role=car['role'], road=car['road'], lane=car['lane'])
            if car['role'] in ('lead', 'rear', 'side', 'opposite', 'cross'):
                raise RuntimeError('배경 교통 필수 차량 생성 실패 ' + car['role'])
            return
        self.active[actor.id] = (actor, car)
        self.d.roles[actor.id] = 'background'
        self.autopilot(actor, car)
        ego_s = car.get('trigger', self.d.start_s)
        self.guide(actor, car, lane(w), ego_s)
        self.signal(actor, w, tf.location, ego_s, 0., 0.)
        # 첫 앞차는 생성 직후부터 좌측을 예고한다. 두 차의 출발 간격을 유지한다.
        if car['role'] in ('lead', 'side'):
            self.start_wait[actor.id] = self.d.ticks + 40
            self.tm.set_desired_speed(actor, 0.)
        if car['role'].startswith('s4_') or car['role'] == 'same_direction':
            fwd = tf.get_forward_vector()
            # 앞차와 둘째 신호까지 15m밖에 안 남은 7번 도로 합류차는 정지 상태에서 가속한다.
            if car.get('route_s', 0) <= car.get('trigger', 0) and car['road'] != 7:
                actor.set_target_velocity(self.d.carla.Vector3D(x=fwd.x * car['speed_kmh'] / 3.6,
                                                                y=fwd.y * car['speed_kmh'] / 3.6))
        if car['role'].startswith('s4_'):
            self.s4_count += 1
        self.d._log('background_spawn', actor_id=actor.id, role=car['role'], count=len(self.active))
        return True

    def autopilot(self, actor, car):
        self.log.call(self.d.ticks, 'autopilot_on', actor.id, actor.set_autopilot, True, self.port)
        tm = self.tm
        tm.auto_lane_change(actor, False)
        tm.distance_to_leading_vehicle(actor, 18. if car['role'] == 'rear' else 10.)
        tm.ignore_lights_percentage(actor, 0.)
        tm.ignore_signs_percentage(actor, 0.)
        tm.ignore_vehicles_percentage(actor, 0.)
        tm.ignore_walkers_percentage(actor, 0.)
        # TM 자동 조명은 직진 중 수동으로 켠 방향지시등도 지운다.
        tm.update_vehicle_lights(actor, False)
        tm.set_desired_speed(actor, 30. if actor.id in self.slow_curve else float(car['speed_kmh']))

    def guide(self, actor, car, current, ego_s, road_s=None):
        previous, pending = self.last_path.get(actor.id, (None, []))
        # 2번 도로는 12m뿐이다. 안쪽으로 진입한 차에 뒤늦게 11번 출구를 다시 권하지 않는다.
        # 6번 도로 끝은 s≈85.5다. 5틱 표본 사이 이동까지 감안해 s=52부터 늦은 변경으로 본다.
        if ((current == (2, 2) and previous == (2, 1))
                or (current == (6, -2) and previous == (6, -1) and road_s is not None and road_s >= 52)):
            self.straight_only.add(actor.id)
        elif current != previous:
            self.straight_only.discard(actor.id)
        protect_walk = self.d.enabled('S5') and ego_s < 600
        if actor.id in self.straight_only:
            straight = (1, 2) if current == (2, 2) else (7, -2)
            turns = [straight] + next_lanes(straight, car['track'], protect_walk=protect_walk)[:3]
        else:
            # 1→8→4에서 이미 예고한 468 우회전은 횡단 보호가 끝나도 476 경유를 유지한다.
            keep_468 = current in ((1, 2), (8, 2), (4, -2)) and (13, -2) in pending
            turns = next_lanes(current, car['track'], bypass=ego_s >= 430,
                               protect_walk=protect_walk, keep_468=keep_468)
        # 안쪽 10/1은 중심선을 따라도 차체가 빙판에 걸린다. TM에 그 경로를 예약하지 않는다.
        if self.areas.ice and (10, 1) in turns:
            turns = turns[:turns.index((10, 1))]
        if not turns:
            return False
        if current == previous and pending and pending == turns[:len(pending)]:
            return True
        # 계획한 직진 차로에 진입했고 목표가 세 개 이상 남으면 TM 경로 버퍼를 유지한다.
        # 분기, 좌회전 준비, 우회로 변경, 이탈 때는 즉시 다시 준다.
        if (current not in self.forks and current not in TURN and len(pending) >= 4
                and pending[0] == current and pending[1:] == turns[:len(pending)-1]):
            self.last_path[actor.id] = (current, pending[1:])
            return True
        path = []
        source = current
        for key in turns:
            via = self.connectors.get((source, key))
            if via is not None:
                path.append(via)
            path.append(self.targets[key])
            source = key
        self.log.call(self.d.ticks, 'set_path', actor.id, self.tm.set_path, actor, path)
        self.last_path[actor.id] = (current, turns)
        return True

    def signal(self, actor, w, p, ego_s, speed, brake):
        plan = self.last_path.get(actor.id, (None, []))
        right = self.lamps.direction(actor.id, w, p, plan, ego_s, self.areas.ice, speed, self.d.ticks)
        self.lamps.apply(actor, right, self.d.weather_now, brake)

    def change_lane(self, actor, right):
        # 차로 이동 중 매 검사마다 같은 강제 변경을 다시 지시하지 않는다.
        last = self.last_change.get(actor.id)
        if last is not None and self.d.ticks - last < 20:
            return False
        w = self.road_map.get_waypoint(actor.get_transform().location)
        self.lamps.changing[actor.id] = (lane(w), right, self.d.ticks)
        self.lamps.apply(actor, right, self.d.weather_now, actor.get_control().brake)
        self.log.call(self.d.ticks, 'force_lane_change', actor.id, self.tm.force_lane_change, actor, right)
        self.last_change[actor.id] = self.d.ticks
        return True

    def add_same_direction(self, snap, ego_s):
        for plan in self.same_pending[:]:
            if ego_s < plan['trigger']:
                continue
            # 혼잡하면 다음 검사까지 기다리고 합류 구간을 지나면 건너뛴다.
            if ego_s > plan['trigger'] + 12:
                self.same_pending.remove(plan)
                continue
            if plan['zone'] == 'S4' and self.d.walker_state not in ('off', 'done'):
                continue
            point = self.d.b.route['points'][plan['route_s']]
            right = self.road_map.get_waypoint(self.d.carla.Location(x=point['x'], y=-point['y']))
            w = right.get_left_lane()
            if w is None or w.is_junction or lane(w) not in ((10, -1), (7, 1), (6, 1), (5, 1)):
                continue
            p = w.transform.location
            # 맞은편 차량은 합류 간격에서 제외하고 같은 방향 앞뒤는 22m 이상 비운다.
            forward = w.transform.get_forward_vector()
            states = (snap.find(key) for key in self.active)
            nearby = (st.get_transform() for st in states if st is not None)
            if any(p.distance(tf.location) < 22 and
                   (p.distance(tf.location) < 6 or forward.dot(tf.get_forward_vector()) > 0)
                   for tf in nearby):
                continue
            # 역주행 차와 S5 뒤차는 TM 관리 차량이 아니다. 바로 옆에 갑자기 나타나지 않게 한다.
            special = (getattr(self.d, 'onc', None), getattr(self.d, 'follower', None))
            nearby = (snap.find(a.id) for a in special if a is not None)
            if any(st is not None and p.distance(st.get_transform().location) < 7 for st in nearby):
                continue
            car = dict(plan, road=w.road_id, lane=w.lane_id, s=w.s)
            if self.spawn(car):
                self.same_pending.remove(plan)
                self.d._log('same_direction_spawn', ego_s=round(ego_s, 2), **car)

    def add_s4(self, snap, ego_s, lateral):
        if not self.s4_pending or self.d.ticks % 5 or ego_s < self.d.s4['trigger_ego_s']:
            return
        for planned in self.s4_pending[:]:
            car = planned
            if car['role'] == 's4_side':
                # 비킨 위치에 맞춰 뒤에서 합류한다. 교차로 안이나 자차 차로에는 놓지 않는다.
                rear_s = round(ego_s - car['behind_m'])
                if lateral > -2.8 or rear_s < self.d.s4['shoulder_space_s'][0] + 2:
                    continue
                point = self.d.b.route['points'][rear_s]
                right = self.road_map.get_waypoint(self.d.carla.Location(x=point['x'], y=-point['y']))
                left = right.get_left_lane()
                if (left is None or left.is_junction or left.lane_id * right.lane_id <= 0
                        or left.lane_type != self.d.carla.LaneType.Driving):
                    continue
                car = dict(planned, road=left.road_id, lane=left.lane_id, s=left.s)
            w = self.road_map.get_waypoint_xodr(car['road'], car['lane'], car['s'])
            p = w.transform.location
            # 기존 차량이 있으면 다음 검사 때 다시 시도한다.
            states = (snap.find(key) for key in self.active)
            if any(st is not None and p.distance(st.get_transform().location) < 15 for st in states):
                continue
            if self.spawn(car):
                self.s4_pending.remove(planned)
                self.d._log('s4_traffic_spawn', count=self.s4_count, role=car['role'],
                            road=car['road'], lane=car['lane'], road_s=round(car['s'], 2),
                            ego_s=round(ego_s, 2), lateral_m=round(lateral, 2))

    def merge_neighbors(self, snap, aid):
        for key in (*self.active, self.d.ego.id):
            if key != aid:
                state = snap.find(key)
                if state is not None:
                    yield state

    def follow_merge(self, snap, ego_s):
        for aid, merge in list(self.merging.items()):
            state = snap.find(aid)
            if state is None:
                continue
            actor, car = self.active[aid]
            w = self.road_map.get_waypoint(state.get_transform().location)
            if merge.drive(actor, state, w, self.merge_neighbors(snap, aid), self.d.carla):
                self.autopilot(actor, car)
                self.guide(actor, car, lane(w), ego_s, w.s)
                self.merging.pop(aid)
                self.signal(actor, w, state.get_transform().location, ego_s,
                            state.get_velocity().length(), actor.get_control().brake)
                self.d._log('ice_merge_end', actor_id=aid, road=w.road_id, lane=w.lane_id, road_s=w.s)
            else:
                self.lamps.apply(actor, merge.right, self.d.weather_now, actor.get_control().brake)

    def start_merge(self, actor, w):
        aid = actor.id
        self.lamps.changing.pop(aid, None)
        self.lamps.apply(actor, w.road_id != 1, self.d.weather_now, actor.get_control().brake)
        self.log.call(self.d.ticks, 'autopilot_off', aid, actor.set_autopilot, False, self.port)
        self.merging[aid] = IceMerge(w)
        self.last_path.pop(aid, None)
        self.d._log('ice_merge_start', actor_id=aid, road=w.road_id, lane=w.lane_id, road_s=w.s)

    def ice_approach(self, actor, car, w):
        key, aid = lane(w), actor.id
        # 23번 교차로를 완전히 나온 뒤 직선 100m 안에서 바깥쪽으로 합류한다.
        # 1번은 첫 앞차가 좌측으로 옮기지 못하면 두 직진 차로가 모두 빙판으로 이어진다.
        slow = key in ICE_INNER or key in ICE_OUTER
        if slow != (aid in self.slow_curve):
            if slow:
                self.slow_curve.add(aid)
            else:
                self.slow_curve.discard(aid)
            self.log.call(self.d.ticks, 'curve_speed', aid, self.tm.set_desired_speed,
                          actor, 30. if slow else float(car['speed_kmh']))
        if (key == (1, -2) and 76 <= w.s < 88 or key == (17, 1)
                or key == (10, 1) and w.s >= 90):
            self.start_merge(actor, w)
            return True
        return False

    def update(self, snap, ego_s, lateral=0.):
        on_ice = self.ego_on_ice(snap)
        # TM 등록 해제와 액터 삭제 사이에 동기 틱을 하나 둔다.
        for aid, (actor, frame) in list(self.retiring.items()):
            if snap.frame > frame:
                self.log.call(self.d.ticks, 'destroy', aid, destroy_actors, [actor])
                self.retiring.pop(aid)
                self.d._log('background_unroutable_removed', actor_id=aid, ice_overlap=on_ice,
                            ego_s=round(ego_s, 2))
        # 배경 차 생성 직후 빙판 마찰이 풀리는 현상 때문에 생성만 미룬다.
        if not on_ice:
            for car in self.initial_pending:
                self.spawn(car)
            self.initial_pending.clear()
            if self.rear is not None and ego_s >= 44:
                self.spawn(self.rear)
                self.rear = None
            self.add_s4(snap, ego_s, lateral)
        if self.merging:
            self.follow_merge(snap, ego_s)
        if self.d.ticks % 5:
            return
        if not on_ice:
            self.add_same_direction(snap, ego_s)
        for aid, (actor, car) in list(self.active.items()):
            state = snap.find(aid)
            if state is None or aid in self.merging:
                continue
            p = state.get_transform().location
            w = self.road_map.get_waypoint(p)
            if aid in self.start_wait:
                if self.d.ticks < self.start_wait[aid]:
                    self.signal(actor, w, p, ego_s, 0., actor.get_control().brake)
                    continue
                self.tm.set_desired_speed(actor, float(car['speed_kmh']))
                del self.start_wait[aid]
            # 우회를 놓친 차는 보행자가 배치된 시점부터 건너편에 멈출 때까지 양보한다.
            crossing = self.d.walker_state in ('ready', 'walking', 'in_lane', 'cleared')
            if aid in self.yielding and not crossing:
                self.log.call(self.d.ticks, 'resume', aid, self.tm.set_desired_speed, actor, float(car['speed_kmh']))
                self.yielding.remove(aid)
            if w.is_junction:
                self.signal(actor, w, p, ego_s, state.get_velocity().length(), actor.get_control().brake)
                continue
            current = lane(w)
            if self.areas.ice and self.ice_approach(actor, car, w):
                continue
            toward_walk = (current == (18, 4) or (current in ((5, 1), (5, 2)) and w.s > 94)
                           or (current in ((5, -1), (5, -2)) and 35 < w.s < 76))
            if crossing and toward_walk and aid not in self.yielding:
                self.log.call(self.d.ticks, 'yield_pedestrian', aid, self.tm.set_desired_speed, actor, 0.)
                self.yielding.add(aid)
            # 변경을 시작할 수 있는 곳은 긴 진입로 앞부분뿐이다. 30m에 조향 여유를 더한다.
            # 1번은 s 증가, 20번은 s 감소 방향이다. 6번 안쪽은 직진 대안이 있다.
            right = lane_change(current, w.s, ego_s, self.areas.ice)
            if right is not None:
                if tm_gap(w, state, right, self.merge_neighbors(snap, aid)):
                    self.change_lane(actor, right)
                elif self.areas.ice and current == (1, -2):
                    # 첫 곡선은 변경할 거리가 짧다. 옆 차가 접근하면 s=76까지 기다리지 않는다.
                    self.start_merge(actor, w)
                    continue
            guided = self.guide(actor, car, current, ego_s, w.s)
            self.signal(actor, w, p, ego_s, state.get_velocity().length(), actor.get_control().brake)
            if guided:
                continue
            # 짧은 진입로나 교차로에서는 강제 차로 변경 대신 현재 차로를 유지한다.
            ego = snap.find(self.d.ego.id)
            if ego is None:
                continue
            distance = p.distance(ego.get_transform().location)
            if distance > 120 and self.areas.contains(p.x, p.y):
                self.log.call(self.d.ticks, 'autopilot_off', aid, actor.set_autopilot, False, self.port)
                self.retiring[aid] = (actor, snap.frame)
                self.active.pop(aid)
                self.last_path.pop(aid, None)
                self.last_change.pop(aid, None)
                self.lamps.changing.pop(aid, None)
                self.lamps.sent.pop(aid, None)
                self.straight_only.discard(aid)
                self.slow_curve.discard(aid)
                self.d._log('background_unroutable_retiring', actor_id=aid, distance_m=round(distance, 1))

    def close(self):
        self.d._log('s4_traffic_end', enabled=self.s4_enabled, count=self.s4_count)
        for actor, _ in self.active.values():
            try:
                actor.set_autopilot(False, self.port)
            except RuntimeError:
                pass
        destroy_actors([actor for actor, _ in self.active.values()] +
                       [actor for actor, _ in self.retiring.values()])
        self.retiring.clear()
        self.active.clear()
        if self.tm is not None:
            try:
                self.tm.set_synchronous_mode(False)
                self.tm.shut_down()
            except RuntimeError as exc:
                self.d._log('background_cleanup_error', error=str(exc))
            self.tm = None
