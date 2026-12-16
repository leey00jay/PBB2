"""정답값 기록 (평가·연출 전용). 자율주행 쪽 토픽으로 절대 내보내지 않는다."""
import math

from .convert import yaw_to_map, map_to_base_points

LIGHT_STATE = {'Red': 'RED', 'Yellow': 'YELLOW', 'Green': 'GREEN', 'Off': 'OFF', 'Unknown': 'UNKNOWN'}


class TruthWriter:
    def __init__(self, world, ego, roles=None, light_ids=None):
        import carla
        self.carla = carla
        self.world = world
        self.map = world.get_map()
        self.ego = ego
        self.roles = roles if roles is not None else {}   # actor id -> 역할 이름
        self.info = {}
        self.light_ids = set(light_ids or [])
        self.lights = []
        for tl in world.get_actors().filter('traffic.traffic_light'):
            oid = str(tl.get_opendrive_id())
            if not self.light_ids or oid in self.light_ids:
                self.lights.append((oid, tl))

    def _info(self, actor):
        if actor.id not in self.info:
            e = actor.bounding_box.extent
            self.info[actor.id] = {'type': actor.type_id,
                                   'size_m': [round(2 * e.x, 3), round(2 * e.y, 3), round(2 * e.z, 3)],
                                   'box_center_z': round(actor.bounding_box.location.z, 3)}
        return self.info[actor.id]

    def collect(self, snapshot, ego_state):
        """한 틱의 정답: 다른 차·보행자, 신호 상태."""
        et = ego_state.get_transform()
        ex, ey, eyaw = et.location.x, -et.location.y, yaw_to_map(et.rotation.yaw)
        actors = []
        for actor in self.world.get_actors():
            t = actor.type_id
            if actor.id == self.ego.id or not (t.startswith('vehicle.') or t.startswith('walker.pedestrian')):
                continue
            state = snapshot.find(actor.id)
            if state is None:
                continue
            tf = state.get_transform()
            v = state.get_velocity()
            info = self._info(actor)
            x, y = tf.location.x, -tf.location.y
            rel = map_to_base_points([[x, y]], ex, ey, eyaw)[0]
            actors.append({'id': actor.id, 'role': self.roles.get(actor.id, ''),
                           'class': 'PEDESTRIAN' if t.startswith('walker') else 'VEHICLE',
                           'type': info['type'], 'size_m': info['size_m'],
                           'x': round(x, 3), 'y': round(y, 3), 'z': round(tf.location.z, 3),
                           'yaw': round(yaw_to_map(tf.rotation.yaw), 4),
                           'vx': round(v.x, 3), 'vy': round(-v.y, 3),
                           'base_x': round(float(rel[0]), 3), 'base_y': round(float(rel[1]), 3),
                           'distance_m': round(math.hypot(x - ex, y - ey), 2)})
        lights = []
        for oid, tl in self.lights:
            lights.append({'opendrive_id': oid, 'state': LIGHT_STATE.get(str(tl.get_state()), 'UNKNOWN')})
        weather = self.world.get_weather()
        waypoint = self.map.get_waypoint(et.location, project_to_road=False, lane_type=self.carla.LaneType.Any)
        return {'stamp': round(snapshot.timestamp.elapsed_seconds, 4), 'frame': snapshot.frame,
                'ego': {'x': round(ex, 3), 'y': round(ey, 3), 'yaw': round(eyaw, 4),
                        'lane_type': str(waypoint.lane_type) if waypoint is not None else None},
                'weather': {k: float(getattr(weather, k)) for k in
                            ('precipitation', 'wetness', 'sun_altitude_angle')},
                'actors': actors, 'traffic_lights': lights}
