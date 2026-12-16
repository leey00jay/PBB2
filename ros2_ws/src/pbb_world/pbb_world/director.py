"""연출기: config/scenario.json 을 읽고 자차 경로 진행도(정답)로 사건을 일으킨다.

브리지 안에서 tick마다 불린다. 결과는 events.jsonl, groundtruth.jsonl, /scenario/status(화면·기록 전용).
자율주행 쪽 토픽에는 아무것도 내보내지 않는다.
"""
import json
import math
import random

from .background import BackgroundTraffic
from .contamination import Contamination
from .groundtruth import TruthWriter
from .props import friction_box, spawn_vehicle_at, spawn_walker, shoulder_offset, VAN_TYPE
from .redlight import FirstRedLight, SignalCycles, bumper_gap
from .simple_drive import PathFollower
from .world_setup import weather_from, blend_weather, carla_transform_at, destroy_actors


def oncoming_ready(c, s, speed):
    """직선 진입 뒤 가속을 기다리되 저속 시험에서도 검출 거리 전에 출발한다."""
    return s >= c['trigger_ego_s'] and (
        speed * 3.6 >= c['minimum_approach_kmh'] or s >= c['latest_trigger_ego_s'])


class Director:
    def __init__(self, bridge, run_dir, start_s):
        import carla
        from std_msgs.msg import String
        self.String = String
        self.carla = carla
        self.b = bridge
        self.world = bridge.world
        self.sc = bridge.scenario
        self.tr = bridge.tracker
        self.start_s = start_s
        self.selected_zone = bridge.get_parameter('zone').value
        self.closed = False
        self.red = None
        self.cycles = None
        self.traffic = None
        self.actors = []
        self.roles = {}
        self.events = (run_dir / 'events.jsonl').open('w', buffering=1)
        self.gt_file = (run_dir / 'groundtruth.jsonl').open('w')
        self.run_dir = run_dir
        self.status_pub = bridge.create_publisher(String, '/scenario/status', 10)
        self.sim = 0.0
        self.zone = ''
        self.last_event = ''
        self.ticks = 0
        self.ego = bridge.ego
        self._log('director_start', start_s=start_s, seed=bridge.seed)
        try:
            self._setup()
            bridge.choices['traffic'] = dict(planned=0, initial=0)
            bridge.choices['s4_traffic'] = dict(enabled=False, planned=0, cars=[])
            if bridge.get_parameter('background_traffic').value:
                self.traffic = BackgroundTraffic(self)
            self.cycles = SignalCycles(self.world, self.rng, self.red)
            bridge.choices['light_groups'] = self.cycles.initial
            self._log('run_choices', seed=bridge.seed, **bridge.choices)
        except BaseException:
            self.close()
            raise

    def _setup(self):
        bridge, start_s = self.b, self.start_s
        # 날씨
        self.presets = self.sc['weather_presets']
        cur = self.sc['weather'][0]['preset']
        for w in self.sc['weather']:
            if w['at_s'] <= start_s:
                cur = w['preset']
        self.weather_now = dict(self.presets[cur])
        self.weather_blend = None          # (시작 날씨, 목표, 시작 시각, 길이)
        self.weather_done = {w['at_s'] for w in self.sc['weather'] if w['at_s'] <= start_s}
        # 첫 신호 빨간불
        fr = self.sc['first_red_light']
        self.first_line = next(l['stop_line'] for l in bridge.lights
                               if l['opendrive_id'] == fr['opendrive_id'])
        self.rng = random.Random(bridge.seed)
        hold = self.rng.randint(3, 10)
        max_red = fr['max_red_s'] + hold - fr['stopped_hold_s']
        self.red = FirstRedLight(self.world, fr['opendrive_id'], fr['stop_line_s'], fr['trigger_s'],
                                 max_red_s=max_red, hold_s=hold, managed=True) \
            if self.enabled('S1') and start_s < fr['trigger_s'] else None
        # 소품 (정지 물체는 처음에 다 놓는다)
        self._place_static()
        # S2 빙판
        self.normal_friction = self.ego.get_physics_control().wheels[0].tire_friction
        self.ice = self.sc['S2_ice']
        self.ice_box = None
        self.ice_inside = False
        if self.enabled('S2') and start_s < self.ice['s_end']:
            self._place_ice()
        # S3 역주행차
        self.s3 = self.sc['S3_oncoming'].copy()
        self.s3['oncoming_speed_kmh'] = self.rng.randint(int(self.s3['oncoming_speed_kmh']), 40)
        bridge.choices.update(stopped_hold_s=hold, max_red_s=max_red,
                              oncoming_speed_kmh=self.s3['oncoming_speed_kmh'])
        self.onc = None
        self.onc_state = 'wait' if self.enabled('S3') and start_s < self.s3['latest_trigger_ego_s'] else 'off'
        self.onc_logged75 = False
        # S5 보행자·뒤차
        self.s5 = self.sc['S5_pedestrian']
        self.walker = None
        self.walker_state = 'wait' if self.enabled('S5') and start_s < self.s5['pedestrian_s'] - 25 else 'off'
        self.follower = None
        self.follow_state = 'wait' if self.enabled('S5') and start_s < self.s5['follower_spawn_ego_s'] + 30 else 'off'
        # S4 오염
        self.s4 = self.sc['S4_contamination']
        fc = bridge.sensor_cfg['front_camera']
        self.contam = Contamination(fc['width'], fc['height'], style=self.s4.get('style', 'ink'),
                                    grow_s=self.s4['grow_s'])
        self.contam_on = False
        self.stop_since = None
        self.ended = False
        self.truth = TruthWriter(self.world, self.ego, self.roles,
                                 light_ids=[str(x) for x in ('958', '943', '962')])

    def enabled(self, zone):
        return not self.selected_zone or self.selected_zone == zone

    # ---------- 기록 ----------
    def _log(self, event, **kw):
        # 기존 stamp는 telemetry와 맞추고, 명령 발행 시각과 대조할 원시각도 남긴다.
        sim = getattr(self, 'sim', 0.0)
        rec = {'stamp': round(sim, 3), 'stamp_raw': sim, 'event': event}
        rec.update(kw)
        self.events.write(json.dumps(rec, ensure_ascii=False) + '\n')
        self.last_event = event
        if hasattr(self, 'b'):
            self.b.get_logger().info('사건: ' + event)

    # ---------- 배치 ----------
    def _lw(self, s):
        return self.tr.point_at(s)[3]['lane_width']

    def _add(self, actors, role):
        for a in actors:
            if a is not None:
                self.actors.append(a)
                self.roles[a.id] = role

    def _place_static(self):
        # S5 가림용 밴
        if self.enabled('S5'):
            s5 = self.sc['S5_pedestrian']
            van = spawn_vehicle_at(self.world, self.tr, s5['van_s'], shoulder_offset(self._lw(s5['van_s'])),
                                   VAN_TYPE, 'parked_van')
            self._add([van], 'parked_van')
        self._log('static_props_placed', count=len(self.actors))

    def _place_ice(self):
        """곡선을 덮는 마찰 상자 하나만 둔다. 미끄러질 수 있는 갓길은 비운다."""
        s0, s1 = self.ice['s_start'], self.ice['s_end']
        self.ice_box, self.ice_geom = friction_box(self.world, self.tr, s0, s1, self.ice['friction'])
        self.actors.append(self.ice_box)
        # 화면 전용. 마찰 상자의 map 중심·방향·반길이·반폭과 시작점의 노면 높이.
        self.ice_floor = (*self.ice_geom, self.tr.point_at(s0)[3]['z'])
        self.kick_started = None
        self.kick_remaining = 0.
        hx, hy = self.ice_geom[-2:]
        self._log('ice_placed', s=[s0, s1], friction=self.ice['friction'],
                  box_half=[round(hx, 1), round(hy, 1)], cones=0)

    def _in_ice(self, x, y):
        if self.ice_box is None:
            return False
        bx, by, yaw, hx, hy = self.ice_geom
        dx, dy = x - bx, y - by
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        return abs(lx) <= hx and abs(ly) <= hy

    def _ice_kick(self, sim, s, speed, snap):
        """한 번의 요 각충격량을 여러 물리 틱에 나눠 자차에만 가한다."""
        cfg = self.ice.get('kick')
        if not cfg:
            return
        if self.kick_started is None:
            if not (self.ice_inside and cfg['trigger_s'] <= s < self.ice['s_end'] and speed > 1.
                    and cfg['angular_impulse_nms'] > 0 and cfg['duration_s'] > 0):
                return
            # 지도 yaw는 왼쪽이 양수, CARLA의 전역 z 회전은 오른쪽이 양수다.
            bend = math.remainder(self.tr.point_at(s+1.)[2] - self.tr.point_at(s-1.)[2], 2*math.pi)
            if abs(bend) < 1e-5:
                return
            self.kick_z = -math.copysign(cfg['angular_impulse_nms'], bend)
            self.kick_started = sim
            self.kick_remaining = cfg['duration_s']
            self._log('ice_kick_start', actor_id=self.ego.id, ego_s=round(s, 3),
                      speed_mps=round(speed, 3), impulse_z_nms=self.kick_z, duration_s=self.kick_remaining)
        if self.kick_remaining is None:
            return
        if not self.ice_inside or self.kick_remaining < 1e-7:
            self._log('ice_kick_end', actor_id=self.ego.id, ego_s=round(s, 3),
                      elapsed_s=round(sim-self.kick_started, 4),
                      applied_z_nms=round(self.kick_z*(1.-self.kick_remaining/cfg['duration_s']), 3))
            self.kick_remaining = None
            return
        step = min(snap.timestamp.delta_seconds, self.kick_remaining)
        impulse = self.kick_z * step / cfg['duration_s']
        # UE의 관성 단위는 kg·cm². CARLA 0.9.16은 입력에 π/180을 곱한다.
        self.ego.add_angular_impulse(self.carla.Vector3D(z=math.degrees(impulse * 10000.)))
        self.kick_remaining -= step

    # ---------- tick ----------
    def before_tick(self, sim):
        self.cycles.update(sim)

    def after_tick(self, sim, snap, ego_state, s, speed):
        self.sim = sim
        self.ticks += 1
        tf = ego_state.get_transform()
        ex, ey = tf.location.x, -tf.location.y
        # 주행 중 TM 변경은 world.tick이 반환한 뒤 이 한 곳에서만 한다.
        lamps = None
        if self.traffic is not None:
            lamps = self.traffic.lamps.sample(self)
            x, y, yaw, _ = self.tr.point_at(s)
            lateral = -(ex - x) * math.sin(yaw) + (ey - y) * math.cos(yaw)
            self.traffic.update(snap, s, lateral)
        self._zones(s)
        self._weather(sim, s)
        if self.red is not None:
            gap = bumper_gap(dict(x=ex, y=ey, yaw=-math.radians(tf.rotation.yaw)), self.first_line)
            for e in self.red.update(sim, s, speed, gap):
                self._log(e.pop('event'), **e)
        was_inside = self.ice_inside
        if self.ice_box is not None:
            inside = self._in_ice(ex, ey)
            if inside != self.ice_inside:
                self._log('ice_enter' if inside else 'ice_exit', ego_s=round(s, 1), speed_kmh=round(speed * 3.6, 1))
                self.ice_inside = inside
            self._ice_kick(sim, s, speed, snap)
        self._oncoming(sim, snap, s, speed)
        self._pedestrian(sim, snap, s, speed, ego_state)
        self._follower(snap, s, speed, tf)
        if self.enabled('S4'):
            self._s4(sim, s, speed)
        if self.selected_zone:
            zone_end = next(z['s_end'] for z in self.sc['zones'] if z['name'] == self.selected_zone)
            if s >= zone_end and not self.ended:
                self._finish('zone_end', sim, s)
        if not self.ended and s >= self.tr.length - 4 and speed < 0.2:
            self._finish('route_end', sim, s)
        truth = self.truth.collect(snap, ego_state)
        if lamps is not None:
            truth['vehicle_lights'] = lamps
        self.gt_file.write(json.dumps(truth) + '\n')
        if self.ticks % 20 == 0:
            self.gt_file.flush()
        if self.ticks % 4 == 0 or was_inside != self.ice_inside:
            msg = {'stamp': round(sim, 2), 'zone': self.zone, 'title': self._title(), 'event': self.last_event,
                   'ego_s': round(s, 1), 'ice_inside': self.ice_inside,
                   'normal_friction': self.normal_friction, 'ice_friction': self.ice['friction']}
            if self.ice_box is not None:
                msg['ice_floor'] = self.ice_floor
            self.status_pub.publish(self.String(data=json.dumps(msg, ensure_ascii=False)))

    def _title(self):
        for z in self.sc['zones']:
            if z['name'] == self.zone:
                return z['title']
        return ''

    def _zones(self, s):
        zone = ''
        for z in self.sc['zones']:
            if z['s_start'] <= s < z['s_end']:
                zone = z['name']
        if zone != self.zone:
            if self.zone:
                self._log('zone_exit', zone=self.zone, ego_s=round(s, 1))
            if zone:
                self._log('zone_enter', zone=zone, ego_s=round(s, 1))
            self.zone = zone
            self.b.zone = zone

    def _weather(self, sim, s):
        for w in self.sc['weather']:
            if w['at_s'] not in self.weather_done and s >= w['at_s']:
                self.weather_done.add(w['at_s'])
                self.weather_blend = (dict(self.weather_now), self.presets[w['preset']], sim, max(0.05, w['blend_s']))
                self._log('weather_change', preset=w['preset'], ego_s=round(s, 1), blend_s=w['blend_s'])
        if self.weather_blend is not None and self.ticks % 2 == 0:
            a, b, t0, L = self.weather_blend
            t = min(1.0, (sim - t0) / L)
            self.weather_now = blend_weather(a, b, t)
            self.world.set_weather(weather_from(self.weather_now))
            if t >= 1.0:
                self.weather_blend = None

    # ---------- S3 ----------
    def _oncoming(self, sim, snap, s, speed):
        carla = self.carla
        c = self.s3
        if self.onc_state == 'off':
            return
        v_lock = c['oncoming_speed_kmh'] / 3.6
        if self.onc_state == 'wait' and oncoming_ready(c, s, speed):
            # 자차 차로를 거꾸로 달리는 길
            pts = [p for p in self.b.route['points'] if p['s'] <= c['oncoming_spawn_s']][::-1]
            path = [(p['x'], -p['y']) for p in pts]
            x, y, yaw, raw = self.tr.point_at(c['oncoming_spawn_s'])
            bp = self.world.get_blueprint_library().find(c['oncoming_type'])
            bp.set_attribute('role_name', 'oncoming')
            self.onc = self.world.try_spawn_actor(bp, carla_transform_at((x, y, yaw + math.pi), raw['z'], lift=0.4))
            if self.onc is None:
                self._log('oncoming_spawn_failed')
                self.onc_state = 'off'
                return
            self._add([self.onc], 'oncoming')
            # 첫 스냅샷부터 주행 속도가 보이도록 생성 틱에도 초기 속도를 준다.
            self.onc.set_target_velocity(carla.Vector3D(x=-math.cos(yaw)*v_lock, y=math.sin(yaw)*v_lock))
            self.onc_path = PathFollower(path, wheelbase=2.5, max_steer_rad=1.2)
            self.onc_state = 'lock'
            self._log('oncoming_spawn', at_s=c['oncoming_spawn_s'], ego_s=round(s, 1),
                      ego_speed_kmh=round(speed * 3.6, 1), slow_start=speed * 3.6 < c['minimum_approach_kmh'])
            self._log('oncoming_speed_locked', gap_m=round(c['oncoming_spawn_s'] - s, 1),
                      ego_s=round(s, 1), target_kmh=c['oncoming_speed_kmh'])
        if self.onc is None:
            return
        st = snap.find(self.onc.id)
        if st is None:
            return
        otf, ov = st.get_transform(), st.get_velocity()
        osp = math.hypot(ov.x, ov.y)
        ox, oy = otf.location.x, -otf.location.y
        o_s = self._s_of(ox, oy, s)
        gap = o_s - s
        # 역주행차만 진행 방향으로 등속 유지. 낙하·노면 높이와 조향은 물리에 맡긴다.
        fwd = otf.get_forward_vector()
        self.onc.set_target_velocity(carla.Vector3D(x=fwd.x * v_lock, y=fwd.y * v_lock, z=ov.z))
        if not self.onc_logged75 and gap <= c['trigger_gap_m']:
            self.onc_logged75 = True
            meet = s + gap * speed / (speed + v_lock)
            self._log('oncoming_within_75m', ego_s=round(s, 1), ego_speed_kmh=round(speed * 3.6, 1),
                      oncoming_speed_kmh=round(osp * 3.6, 2), target_kmh=c['oncoming_speed_kmh'],
                      gap_m=round(gap, 1), meet_s_at_current_speed=round(meet, 1))
        th, br = self.onc_path.pedals(v_lock, osp)
        st_ = self.onc_path.steer(otf.location.x, otf.location.y, otf.rotation.yaw, osp)
        self.onc.apply_control(carla.VehicleControl(throttle=th, brake=br, steer=st_))
        self.onc.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Position |
                                                         carla.VehicleLightState.LowBeam))
        if gap < -c['despawn_behind_m'] or self.onc_path.remaining() < 3:
            self._log('oncoming_removed', ego_s=round(s, 1))
            destroy_actors([self.onc])
            self.onc = None
            self.onc_state = 'off'

    def _s_of(self, x, y, near_s):
        """자차 근처 경로에서 (x, y)의 s. 앞뒤 150m 안에서만 찾는다."""
        best = None
        lo = self.tr.index_at(max(0.0, near_s - 150))
        hi = self.tr.index_at(near_s + 300)
        for i in range(lo, hi + 1, 1):
            px, py = self.tr.pts[i]
            d = (px - x) ** 2 + (py - y) ** 2
            if best is None or d < best[0]:
                best = (d, self.tr.s[i])
        return best[1] if best else near_s

    # ---------- S5 ----------
    def _pedestrian(self, sim, snap, s, speed, ego_state):
        carla = self.carla
        c = self.s5
        if self.walker_state == 'off':
            return
        ps = c['pedestrian_s']
        if self.walker_state == 'wait' and s >= ps - 90:
            x, y, yaw, raw = self.tr.point_at(ps)
            side = -(raw['lane_width'] / 2 + 1.3)
            wx, wy = x - math.sin(yaw) * side, y + math.cos(yaw) * side
            self.walker = spawn_walker(self.world, (wx, -wy, raw['z']), -math.degrees(yaw + math.pi / 2))
            if self.walker is None:
                self._log('pedestrian_spawn_failed')
                self.walker_state = 'off'
                return
            self._add([self.walker], 'pedestrian')
            self.walk_dir = carla.Vector3D(x=-math.sin(yaw), y=-math.cos(yaw), z=0.0)
            self.walk_lane = (x, y, yaw, raw['lane_width'])
            self.walker_state = 'ready'
            self._log('pedestrian_placed', at_s=ps)
        if self.walker is None:
            return
        v = max(speed, 1.0)
        need = v * c['reaction_s'] + v * v / (2 * c['assumed_decel_mps2']) + c['trigger_margin_m']
        t_lane = 1.3 / c['pedestrian_speed_mps']
        dist = ps - s - 2.4       # 앞범퍼에서 보행자 줄까지
        if self.walker_state == 'ready' and dist <= need + v * t_lane:
            self.walker.apply_control(carla.WalkerControl(direction=self.walk_dir, speed=c['pedestrian_speed_mps']))
            self.walker_state = 'walking'
            self.walk_start = sim
            self._log('pedestrian_start', ego_s=round(s, 1), ego_speed_kmh=round(speed * 3.6, 1),
                      distance_m=round(dist, 1), stop_need_m=round(need, 1))
        if self.walker_state in ('walking', 'in_lane', 'cleared'):
            st = snap.find(self.walker.id)
            if st is not None:
                loc = st.get_transform().location
                x, y, yaw, lw = self.walk_lane
                lat = -math.sin(yaw) * (loc.x - x) + math.cos(yaw) * (-loc.y - y)
                if self.walker_state == 'walking' and abs(lat) < lw / 2 + 0.3:
                    self.walker_state = 'in_lane'
                    self._log('pedestrian_in_path', ego_s=round(s, 1), ego_speed_kmh=round(speed * 3.6, 1),
                              distance_m=round(ps - s - 2.4, 1))
                elif self.walker_state == 'in_lane' and lat > lw / 2 + 0.3:
                    self.walker_state = 'cleared'
                    self._log('pedestrian_clear_path', ego_s=round(s, 1))
            if sim - self.walk_start > 9.0:
                self.walker.apply_control(carla.WalkerControl(speed=0.0))
                self.walker_state = 'done'
                self._log('pedestrian_stopped_on_far_side')

    def _follower(self, snap, s, speed, ego_tf):
        carla = self.carla
        c = self.s5
        if self.follow_state == 'off':
            return
        if s >= c['follower_release_s']:
            if self.follower is not None:
                destroy_actors([self.follower])
                self.follower = None
                self._log('follower_removed', ego_s=round(s, 1))
            self.follow_state = 'off'
            return
        if self.follow_state == 'wait' and s >= c['follower_spawn_ego_s']:
            fs = s - c['follower_gap_m']
            x, y, yaw, raw = self.tr.point_at(fs)
            bp = self.world.get_blueprint_library().find('vehicle.toyota.prius')
            bp.set_attribute('role_name', 'follower')
            self.follower = self.world.try_spawn_actor(bp, carla_transform_at((x, y, yaw), raw['z'], lift=0.4))
            if self.follower is None:
                self._log('follower_spawn_failed')
                self.follow_state = 'off'
                return
            self._add([self.follower], 'follower')
            pts = [p for p in self.b.route['points'] if p['s'] >= fs - 2]
            self.f_path = PathFollower([(p['x'], -p['y']) for p in pts], wheelbase=2.7, max_steer_rad=1.2)
            # 출발 속도를 자차와 맞춤
            fwd = self.follower.get_transform().get_forward_vector()
            self.follower.set_target_velocity(carla.Vector3D(x=fwd.x * speed, y=fwd.y * speed, z=0))
            self.follow_state = 'on'
            self._log('follower_spawn', at_s=round(fs, 1), gap_m=c['follower_gap_m'])
        if self.follower is None:
            return
        st = snap.find(self.follower.id)
        if st is None:
            return
        ftf, fv = st.get_transform(), st.get_velocity()
        fsp = math.hypot(fv.x, fv.y)
        gap = math.hypot(ftf.location.x - ego_tf.location.x, ftf.location.y - ego_tf.location.y)
        target = max(0.0, min(11.0, speed + 0.25 * (gap - c['follower_gap_m'])))
        if gap < 30.0 and speed < 1.0:
            target = 0.0
        th, br = self.f_path.pedals(target, fsp)
        stv = self.f_path.steer(ftf.location.x, ftf.location.y, ftf.rotation.yaw, fsp)
        self.follower.apply_control(carla.VehicleControl(throttle=th, brake=br, steer=stv))
        lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
        if br > 0:
            lights |= carla.VehicleLightState.Brake
        self.follower.set_light_state(carla.VehicleLightState(lights))

    # ---------- S4 ----------
    def _s4(self, sim, s, speed):
        c = self.s4
        if not self.contam_on and s >= c['trigger_ego_s'] and self.start_s < c['trigger_ego_s']:
            self.contam_on = True
            self.contam.begin(sim)
            self.b.sink.front_filter = self.contam.apply
            self._log('camera_contamination_start', ego_s=round(s, 1), style=self.contam.style,
                      grow_s=c['grow_s'], final_cover=round(self.contam.covered_fraction(1.0), 2))
        if self.contam_on and not self.ended:
            if speed < 0.2:
                if self.stop_since is None:
                    self.stop_since = sim
            else:
                self.stop_since = None
            stopped = self.stop_since is not None and sim - self.stop_since >= 3.0
            if stopped or sim - self.contam.start > 45.0:
                self._finish('stopped_after_s4' if stopped else 's4_timeout', sim, s)

    def _finish(self, reason, sim, s):
        self.ended = True
        self._log('run_end', reason=reason, ego_s=round(s, 1))
        tmp = self.run_dir / 'run_end.json.tmp'
        tmp.write_text(json.dumps({'stamp': sim, 'ego_s': s, 'reason': reason, 'zone': self.selected_zone}))
        tmp.replace(self.run_dir / 'run_end.json')

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.traffic is not None:
            self.traffic.close()
        if self.cycles is not None:
            self.cycles.release()
        if self.red is not None:
            self.red.release()
        self.b.sink.front_filter = None
        destroy_actors(self.actors)
        self.actors = []
        self._log('director_close')
        self.events.close()
        self.gt_file.close()
