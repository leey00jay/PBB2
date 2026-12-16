"""경로 첫 신호를 자차가 다가올 때 빨간불부터 시작하게 맞춘다 (연출 전용, 기록 남김).

빨간불 -> (자차가 지정 시간 섰거나, 정지선을 넘었거나, 최대 시간) -> 초록불 -> 교차로를 지나면 원래 주기로 돌려 놓음.
"""
import math

EGO_SIZE = (4.89, 2.16)
EGO_FRONT = 2.45


def bumper_gap(row, stop_line):
    """정지선 평면까지 앞범퍼 양 모서리 중 가까운 거리. 음수면 침범."""
    yaw = stop_line['yaw']
    center_gap = ((stop_line['x'] - row['x']) * math.cos(yaw) +
                  (stop_line['y'] - row['y']) * math.sin(yaw))
    angle = row['yaw'] - yaw
    return center_gap - EGO_FRONT * math.cos(angle) - EGO_SIZE[1] / 2 * abs(math.sin(angle))


class FirstRedLight:
    def __init__(self, world, opendrive_id, stop_s, trigger_s, max_red_s=15.0, hold_s=3.0, managed=False):
        import carla
        self.carla = carla
        self.managed = managed
        self.light = None
        for tl in world.get_actors().filter('traffic.traffic_light'):
            if str(tl.get_opendrive_id()) == str(opendrive_id):
                self.light = tl
        self.oid = str(opendrive_id)
        self.stop_s, self.trigger_s = stop_s, trigger_s
        self.max_red, self.hold = max_red_s, hold_s
        self.phase = 'idle'
        self.t_red = None
        self.t_stopped = None

    def update(self, sim, ego_s, ego_speed, front_gap=None):
        """이번 틱에 생긴 사건 목록을 돌려준다."""
        S = self.carla.TrafficLightState
        ev = []
        if self.light is None:
            return ev
        if self.phase == 'idle' and ego_s >= self.trigger_s:
            for tl in self.light.get_group_traffic_lights():
                if not self.managed:
                    tl.freeze(True)
                tl.set_state(S.Red)
            self.phase, self.t_red = 'red', sim
            ev.append({'event': 'first_light_forced_red', 'opendrive_id': self.oid, 'ego_s': round(ego_s, 1),
                       'stop_line_s': self.stop_s, 'max_red_s': self.max_red, 'stopped_hold_s': self.hold,
                       'mode': 'staged_first_junction'})
        elif self.phase == 'red':
            # 시연은 SignalCycles가 그룹 전체를 동결하고 이 그룹의 연출 중에는 건드리지 않는다.
            if not self.managed:
                self.light.set_state(S.Red)
            if front_gap is None:
                front_gap = self.stop_s - ego_s - EGO_FRONT
            near = self.stop_s - 8.0 <= ego_s and front_gap > 0
            if near and ego_speed < 0.2:
                if self.t_stopped is None:
                    self.t_stopped = sim
            else:
                self.t_stopped = None
            passed = front_gap <= 0
            done = (self.t_stopped is not None and sim - self.t_stopped >= self.hold) or passed \
                or (self.t_stopped is None and sim - self.t_red >= self.max_red)
            if done:
                self.light.set_state(S.Green)
                self.phase = 'green'
                ev.append({'event': 'first_light_green', 'opendrive_id': self.oid, 'ego_s': round(ego_s, 1),
                           'red_s': round(sim - self.t_red, 2), 'ran_red': passed,
                           'trigger': 'crossed_stop_line' if passed else
                                      'stopped_hold' if self.t_stopped is not None and sim - self.t_stopped >= self.hold
                                      else 'max_red_time', 'mode': 'staged_first_junction'})
        elif self.phase == 'green':
            if not self.managed:
                self.light.set_state(S.Green)
            if ego_s > self.stop_s + 45.0:
                if not self.managed:
                    for tl in self.light.get_group_traffic_lights():
                        tl.freeze(False)
                self.phase = 'normal'
                ev.append({'event': 'first_light_released_to_normal_cycle', 'opendrive_id': self.oid})
        return ev

    def release(self):
        if not self.managed and self.light is not None and self.phase in ('red', 'green'):
            try:
                for tl in self.light.get_group_traffic_lights():
                    tl.freeze(False)
            except RuntimeError:
                pass


class SignalCycles:
    """CARLA의 freeze가 다른 교차로에도 걸리므로 그룹별로 기본 시간을 직접 센다."""

    def __init__(self, world, rng, first):
        import carla
        self.world, self.first = world, first
        self.start = None
        self.groups, self.initial = [], []
        states = carla.TrafficLightState
        self.red = states.Red
        seen = set()
        lights = world.get_actors().filter('traffic.traffic_light')
        for light in sorted(lights, key=lambda tl: str(tl.get_opendrive_id())):
            if light.id in seen:
                continue
            members = {tl.id: tl for tl in light.get_group_traffic_lights()}
            members[light.id] = light
            seen.update(members)
            group = sorted(members.values(), key=lambda tl: (tl.get_pole_index(), str(tl.get_opendrive_id())))
            ids = [str(tl.get_opendrive_id()) for tl in group]
            phases = []
            end = 0.0
            for tl in group:
                for color, duration in ((states.Green, tl.get_green_time()), (states.Yellow, tl.get_yellow_time()),
                                        (states.Red, tl.get_red_time())):
                    end += duration
                    phases.append((end, tl, color))
            staged = first is not None and first.oid in ids
            offset = 0.0 if staged else rng.random() * end
            current = next(p for p in phases if offset < p[0])
            self.initial.append(dict(ids=ids, cycle_s=end, offset_s=offset,
                                     active_id=str(current[1].get_opendrive_id()),
                                     phase=str(current[2]), remaining_s=current[0] - offset))
            self.groups.append(dict(lights=group, phases=phases, offset=offset, staged=staged, last=None))
        world.freeze_all_traffic_lights(True)

    def update(self, sim):
        if self.start is None:
            self.start = sim
        elapsed = sim - self.start
        for group in self.groups:
            phases = group['phases']
            if group['staged']:
                if self.first.phase in ('red', 'green'):
                    continue
                if self.first.phase == 'normal':
                    # 연출 종료 뒤 해당 방향 황색부터 정상 주기를 잇는다.
                    green_end = next(end for end, tl, color in phases
                                     if tl.id == self.first.light.id and color == self.first.carla.TrafficLightState.Green)
                    group.update(offset=green_end - elapsed, last=None, staged=False)
            t = round(elapsed + group['offset'], 8) % phases[-1][0]
            phase = next(p for p in phases if t < p[0])
            if phase == group['last']:
                continue
            _, active, state = phase
            for tl in group['lights']:
                if tl.id != active.id:
                    tl.set_state(self.red)
            active.set_state(state)
            group['last'] = phase

    def release(self):
        try:
            self.world.freeze_all_traffic_lights(False)
        except RuntimeError:
            pass
