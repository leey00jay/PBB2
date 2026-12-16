"""CARLA 세계 준비: 접속, 맵, 동기 모드, 날씨, 자차 생성, 정리."""
import math

from .carla_server import SERVER_MAP, load_town
from .convert import yaw_to_carla

EGO_BLUEPRINT = 'vehicle.lincoln.mkz_2020'


def connect(port, host='127.0.0.1', timeout=20.0, tries=4):
    import time
    import carla
    last = None
    for _ in range(tries):
        try:
            client = carla.Client(host, port)
            client.set_timeout(60.0)
            if client.get_server_version() != client.get_client_version():
                raise RuntimeError('CARLA 서버·클라이언트 버전이 다름')
            client.set_timeout(timeout)
            return client
        except RuntimeError as exc:
            if '버전' in str(exc):
                raise
            last = exc
            time.sleep(2.0)
    raise RuntimeError(f'CARLA 연결 실패: {last}')


def prepare_world(client, map_name=SERVER_MAP):
    world = load_town(client, map_name)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    settings.substepping = True
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 5
    world.apply_settings(settings)
    world.tick()
    return world, original


def _map_vehicle_ids(world):
    import carla
    L = carla.CityObjectLabel
    return {obj.id for label in (L.Car, L.Truck, L.Bus, L.Motorcycle, L.Bicycle)
            for obj in world.get_environment_objects(label)}


def disable_parked_map_vehicles(world):
    """지도에 남은 정적 차량(차·트럭·버스·오토바이·자전거)을 끈다."""
    ids = _map_vehicle_ids(world)
    if ids:
        world.enable_environment_objects(ids, False)
    return len(ids)


def clear_parked_map_vehicles(world):
    """시나리오 차량 생성 전에 주차 차 층을 내린 뒤 남은 물체도 끈다."""
    import carla
    before = len(_map_vehicle_ids(world))
    world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    world.tick()
    remaining = disable_parked_map_vehicles(world)
    # unload_map_layer는 개수를 반환하지 않아 같은 다섯 분류의 감소량을 기록한다.
    return {'map_vehicles_before_unload': before,
            'unloaded_map_vehicles': max(0, before - remaining),
            'disabled_map_vehicles': remaining}


def weather_from(preset):
    import carla
    return carla.WeatherParameters(**{k: float(v) for k, v in preset.items()})


def blend_weather(a, b, t):
    """두 날씨 사전 사이를 t(0..1)로 섞기."""
    return {k: a[k] + (b[k] - a[k]) * t for k in a}


def carla_transform_at(route_point_xyyaw, z, lift=0.5, lateral=0.0):
    """map 점(x, y, yaw)에서 왼쪽으로 lateral m 옮긴 CARLA Transform."""
    import carla
    x, y, yaw = route_point_xyyaw
    x += -math.sin(yaw) * lateral
    y += math.cos(yaw) * lateral
    return carla.Transform(carla.Location(x=x, y=-y, z=z + lift),
                           carla.Rotation(yaw=yaw_to_carla(yaw)))


def spawn_ego(world, transform, role='ego'):
    bp = world.get_blueprint_library().find(EGO_BLUEPRINT)
    bp.set_attribute('role_name', role)
    if bp.has_attribute('color'):
        bp.set_attribute('color', '255,255,255')
    actor = world.try_spawn_actor(bp, transform)
    if actor is None:
        raise RuntimeError('자차를 놓을 수 없음 (자리가 막힘)')
    return actor


def vehicle_geometry(vehicle):
    """축거(m), 최대 조향각(rad), 조향 곡선."""
    physics = vehicle.get_physics_control()
    wheels = physics.wheels
    front = [(getattr(wheels[0].position, a) + getattr(wheels[1].position, a)) / 2 for a in 'xyz']
    rear = [(getattr(wheels[2].position, a) + getattr(wheels[3].position, a)) / 2 for a in 'xyz']
    wheelbase = math.dist(front, rear) / 100.0
    max_steer = math.radians(max(w.max_steer_angle for w in wheels))
    curve = [[p.x, p.y] for p in physics.steering_curve]
    return wheelbase, max_steer, curve


def destroy_actors(actors):
    for a in actors:
        try:
            if a is not None and a.is_alive:
                if a.type_id.startswith('sensor.'):
                    a.stop()
                a.destroy()
        except RuntimeError:
            pass
