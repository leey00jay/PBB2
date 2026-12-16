"""연출·녹화용 소품(주차차, 보행자, 다른 차) 놓기."""
import math

from .world_setup import carla_transform_at

PARKED_TYPES = ['vehicle.tesla.model3', 'vehicle.audi.a2', 'vehicle.nissan.micra',
                'vehicle.toyota.prius', 'vehicle.mini.cooper_s', 'vehicle.seat.leon']
VAN_TYPE = 'vehicle.mercedes.sprinter'


def shoulder_offset(lane_width):
    # 오른쪽 갓길 위 주차차 중심 (왼쪽 +)
    return -(lane_width / 2 + 1.15)


def find_bp(world, name, role):
    lib = world.get_blueprint_library()
    found = lib.filter(name)
    bp = found[0] if found else lib.filter('vehicle.*')[0]
    if bp.has_attribute('role_name'):
        bp.set_attribute('role_name', role)
    return bp


def spawn_vehicle_at(world, tracker, s, lateral, name, role, yaw_flip=False, lift=0.3):
    import carla
    x, y, yaw, raw = tracker.point_at(s)
    if yaw_flip:
        yaw += math.pi
    tf = carla_transform_at((x, y, yaw), raw['z'], lift=lift, lateral=lateral if not yaw_flip else -lateral)
    actor = world.try_spawn_actor(find_bp(world, name, role), tf)
    if actor is not None:
        actor.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
    return actor


def spawn_parked_row(world, tracker, s_start, s_end, lateral, gap_m=6.5, skip=None, role='parked', start_index=0):
    """s 구간에 주차차를 줄지어 놓는다. skip=(s0, s1) 구간은 비운다."""
    actors = []
    s = s_start
    k = start_index
    while s <= s_end:
        if skip is None or not (skip[0] - 2.5 <= s <= skip[1] + 2.5):
            a = spawn_vehicle_at(world, tracker, s, lateral, PARKED_TYPES[k % len(PARKED_TYPES)], role)
            if a is not None:
                actors.append(a)
            k += 1
        s += gap_m
    return actors


def spawn_walker(world, location, yaw_deg, role='pedestrian'):
    import carla
    lib = world.get_blueprint_library()
    bps = lib.filter('walker.pedestrian.0001') or lib.filter('walker.pedestrian.*')
    bp = bps[0]
    if bp.has_attribute('is_invincible'):
        bp.set_attribute('is_invincible', 'false')
    if bp.has_attribute('role_name'):
        bp.set_attribute('role_name', role)
    tf = carla.Transform(carla.Location(x=location[0], y=location[1], z=location[2] + 1.0),
                         carla.Rotation(yaw=yaw_deg))
    return world.try_spawn_actor(bp, tf)


def lane_path(road_map, carla_location, steps=200, spacing=1.0, opposite=False):
    """그 위치 차로(또는 반대 방향 바깥 차로)를 따라가는 CARLA (x, y) 경로."""
    import carla
    w = road_map.get_waypoint(carla_location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if opposite:
        # 왼쪽으로 넘어가 반대 방향 첫 차로
        k = w
        for _ in range(4):
            nxt = k.get_left_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            k = nxt
            if k.lane_id * w.lane_id < 0:
                break  # 반대 방향 첫 차로(중앙선 옆)
        w = k
    path = [w]
    for _ in range(steps):
        nxt = path[-1].next(spacing)
        if not nxt:
            break
        path.append(nxt[0])
    return [(p.transform.location.x, p.transform.location.y) for p in path], path


def actor_size(actor):
    e = actor.bounding_box.extent
    return [round(2 * e.x, 3), round(2 * e.y, 3), round(2 * e.z, 3)]


def friction_box(world, tracker, s0, s1, friction, margin=1.0):
    """경로 s0~s1(곡선 가능)을 덮는 마찰 상자 하나. 반환: (액터, (중심x, 중심y, yaw, 반길이, 반폭)) map 좌표."""
    import carla
    x0, y0, _, r0 = tracker.point_at(s0)
    x1, y1, _, _ = tracker.point_at(s1)
    xm, ym, _, _ = tracker.point_at((s0 + s1) / 2)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    chord = math.hypot(x1 - x0, y1 - y0)
    sag = math.hypot(xm - cx, ym - cy)
    yaw = math.atan2(y1 - y0, x1 - x0)
    bx, by = (cx + xm) / 2, (cy + ym) / 2          # 현과 호 사이 가운데
    half_w = sag / 2 + r0['lane_width'] / 2 + margin
    bp = world.get_blueprint_library().find('static.trigger.friction')
    bp.set_attribute('friction', str(friction))
    bp.set_attribute('extent_x', str(chord / 2 * 100))     # 단위 cm
    bp.set_attribute('extent_y', str(half_w * 100))
    bp.set_attribute('extent_z', str(300))
    tf = carla.Transform(carla.Location(x=bx, y=-by, z=r0['z'] + 0.5), carla.Rotation(yaw=-math.degrees(yaw)))
    actor = world.spawn_actor(bp, tf)
    return actor, (bx, by, yaw, chord / 2, half_w)
