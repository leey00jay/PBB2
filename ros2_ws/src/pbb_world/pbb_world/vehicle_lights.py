"""배경 차 조명. 방향지시등 비트를 유지하면 CARLA가 점멸시킨다."""
from .route_build import exit_waypoint


def lane_change(key, s, ego_s, ice):
    """TM 요청 구간과 예고에 공통으로 쓰는 방향. 오른쪽 True, 왼쪽 False."""
    if key == (1, -2) and s <= 76.:
        return False
    if ((key == (20, 4) and s >= 52.) or (key == (1, 1) and s >= 80. and ego_s < 600)
            or (ice and key == (7, -1) and s <= 7.) or (key == (6, -1) and s <= 22.)):
        return True
    return None


class VehicleLamps:
    def __init__(self, carla):
        self.L = carla.VehicleLightState
        self.ends = {}
        self.turns = {}
        self.crossings = {}
        self.junctions = {}
        self.changing = {}
        self.sent = {}
        self.readback = True

    def register(self, key, points, branches):
        """지도에서 진입·진출 방향을 한 번만 비교한다. CARLA는 오른쪽 회전이 양수."""
        end = points[-1]
        self.ends[key] = (end.s, abs(end.s - points[0].s))
        for branch in branches:
            dest = exit_waypoint(branch)
            if dest is None:
                continue
            target = dest.road_id, dest.lane_id
            yaw = (dest.transform.rotation.yaw - end.transform.rotation.yaw + 180) % 360 - 180
            direction = yaw > 0 if abs(yaw) > 35 else None
            self.turns[key, target] = direction
            if branch.is_junction:
                self.crossings[key, target] = (branch.junction_id, dest.s)
                self.junctions[branch.road_id, branch.lane_id] = direction, target, dest.s

    def direction(self, aid, w, p, plan, ego_s, ice, speed, tick):
        approach, path = plan
        key = w.road_id, w.lane_id
        if aid in self.changing:
            source, right, issued = self.changing[aid]
            # 차체 중심이 차선을 넘은 뒤에도 목표 차로 중심에 정렬될 때까지 유지한다.
            # 4초 제한은 원래 차로에 정렬된 채 TM이 요청을 무시한 경우에만 쓴다.
            if not w.is_junction and ((key == source and tick - issued < 80)
                                      or p.distance_2d(w.transform.location) > .35):
                return right
            del self.changing[aid]
        if w.is_junction:
            # 분기 입구와 출구는 여러 연결로가 포개진다. 가장 가까운 점이
            # 직진 차로로 찍혀도 진입 전에 TM에 준 회전을 끝까지 유지한다.
            # 15번처럼 두 표본 사이에 통과하는 짧은 진입로도 포함한다.
            for target in path:
                crossing = self.crossings.get((approach, target))
                if crossing and crossing[0] == w.junction_id:
                    planned = self.turns[approach, target]
                    if planned is not None:
                        return planned
                    return lane_change(target, crossing[1], ego_s, ice)
                approach = target
            turn, target, s = self.junctions.get(key, (None, None, 0.))
            if turn is not None:
                return turn
            return lane_change(target, s, ego_s, ice)
        change = lane_change(key, w.s, ego_s, ice)
        if change is not None:
            return change
        if ice and key in ((7, -1), (17, 1), (10, 1)):
            return True
        # 현재 속도로 약 3초 앞을 본다. 짧은 도로가 끼면 그 다음 분기까지 본다.
        if key not in self.ends:
            return None
        distance = abs(self.ends[key][0] - w.s)
        for target in path:
            if distance > max(30., 3.*speed):
                break
            turn = self.turns.get((key, target))
            if turn is not None:
                return turn
            if (key, target) in self.crossings:
                break
            key = target
            distance += self.ends[key][1]
        return None

    def apply(self, actor, right, weather, brake):
        L = self.L
        lights = 0
        if weather['sun_altitude_angle'] < 10. or weather.get('precipitation', 0.) > 80.:
            lights |= L.Position | L.LowBeam
        if weather.get('fog_density', 0.) > 20.:
            lights |= L.Position | L.LowBeam | L.Fog
        if brake > .05:
            lights |= L.Brake
        if right is not None:
            lights |= L.RightBlinker if right else L.LeftBlinker
        if self.sent.get(actor.id) != lights:
            actor.set_light_state(L(lights))
            self.sent[actor.id] = lights

    def sample(self, director):
        """직전 요청과 실제 등 상태를 차량별로 기록한다. 개별 RPC 대신 한 번에 조회한다."""
        if not self.readback or director.ticks % 10:
            return None
        try:
            actual = director.b.sync_log.call(director.ticks, 'vehicle_lights', '',
                                              director.world.get_vehicles_light_states)
        except RuntimeError as exc:
            self.readback = False
            director._log('vehicle_lights_read_error', error=str(exc))
            return None
        expected = dict(self.sent)
        # 외부에서 바뀐 등은 다음 갱신에서 다시 보낸다.
        for aid, mask in expected.items():
            if aid in actual and int(actual[aid]) != mask:
                self.sent.pop(aid, None)
        if director.b.last_lights is not None:
            expected[director.ego.id] = int(director.b.last_lights)
        return {aid: [mask, int(actual[aid]) if aid in actual else None] for aid, mask in expected.items()}
