"""빙판 양쪽 진입로의 배경 차 여유와 차로 변경 보조. 좌표는 CARLA 기준."""
import math

from .simple_drive import PathFollower


# 배경 차 6종 중 가장 큰 차체 4.792 × 2.163m를 어느 각도에서도 감싸는 원.
# 차로 중심 추종 오차와 지도 표본 사이를 위한 여유도 둔다.
TURN_RADIUS = math.hypot(4.8, 2.17) / 2
CLEARANCE = TURN_RADIUS + .75
ICE_INNER = ((7, -1), (17, 1), (10, 1))
ICE_OUTER = ((7, -2), (17, 2), (10, 2))
# 1번 도로 첫 교차로 진입점. 조향을 마치고 TM에 돌려줄 때까지 30m를 남긴다.
FIRST_LIMIT = 119.93 - 30.
STOPPED_GAP = 8. + 1.5  # 앞 간격과 경로 표본·추종 여유
PASS_SPEED = 9.


def ice_distance(ice, p):
    """마찰 사각형까지의 최단 거리. 상자 안은 0m."""
    bx, by, yaw, hx, hy = ice
    x, y = p.x - bx, -p.y - by
    c, s = math.cos(yaw), math.sin(yaw)
    return math.hypot(max(0., abs(c*x + s*y) - hx), max(0., abs(c*y - s*x) - hy))


def lane_traffic(w, p, right, nearby):
    """목표 차로 기준 종거리와 속도. 굽은 길에서는 두 접선의 중간 방향으로 잰다."""
    tf = w.transform
    forward = tf.get_forward_vector()
    for other in nearby:
        otf = other.get_transform()
        delta = otf.location - p
        heading = otf.get_forward_vector()
        if delta.length() > 60 or forward.dot(heading) < .25:
            continue
        tangent = (forward + heading).make_unit_vector()
        side = (tangent.x*delta.y - tangent.y*delta.x) * (1 if right else -1)
        if -1.7 <= side < 5.5:
            yield delta.dot(tangent), side, other.get_velocity().length()


def tm_gap(w, state, right, nearby):
    """TM 요청 지연과 변경 중 목표 차로에서 따라잡는 차량까지 제외한다."""
    speed = state.get_velocity().length()
    for ahead, side, other in lane_traffic(w, state.get_transform().location, right, nearby):
        if side < 1.6:
            continue
        future = ahead + (other - speed)*3.
        if min(ahead, future) < 18 and max(ahead, future) > -18:
            return False
    return True


class IceMerge:
    """TM 변경을 놓친 차만 신호·분기 없는 구간에서 이웃 차로로 완만히 옮긴다."""

    def __init__(self, w):
        self.right = w.road_id != 1
        self.length = 24 if self.right else 12
        self.follow = None
        self.wait = PathFollower([])
        self.yielding = False
        self.passing = False

    def start(self, w):
        points = []
        # 7 → 17 → 10은 도로 번호만 바뀌는 직선이다. 1번은 첫 교차로 전 곡선이다.
        for i in range(self.length + 13):
            src = w if i == 0 else w.next(float(i))[0]
            dst = src.get_right_lane() if self.right else src.get_left_lane()
            a, b = src.transform.location, dst.transform.location
            t = min(1., i / self.length)
            blend = t*t*(3 - 2*t)
            points.append((a.x + (b.x-a.x)*blend, a.y + (b.y-a.y)*blend))
        self.follow = PathFollower(points, wheelbase=2.65, max_steer_rad=1.15)

    def merge_length(self, w, speed, traffic):
        """정차·서행차가 계속 서 있어도 그 뒤에서 합류를 끝낼 공간을 잡는다."""
        if self.right:
            length = min(24, round(3*speed))
        else:
            # 교차로까지의 여유 외에 곡선 추종과 제어권 복귀에도 거리를 남긴다.
            length = min(12, int(FIRST_LIMIT - w.s - 1.25))
        for ahead, side, other in traffic:
            if side > 1.5 and ahead > 0 and other < 2.5:
                length = min(length, int(ahead - STOPPED_GAP))
        return max(12 if self.right else 7, length)

    def drive(self, actor, state, w, nearby, carla):
        arrived = (w.road_id, w.lane_id) in (ICE_OUTER if self.right else ((1, -1),))
        # TM 해제와 첫 직접 제어 사이의 한 틱에 이미 옮겨갔으면 다시 바꾸지 않는다.
        if arrived and self.follow is None:
            return True
        tf = state.get_transform()
        p = tf.location
        speed = state.get_velocity().length()
        traffic = list(lane_traffic(w, p, self.right, nearby))
        if self.follow is None:
            self.length = self.merge_length(w, speed, traffic)
        remaining = self.length - (self.follow.i if self.follow else 0)
        cruise = 8. if self.right else 6.5
        if self.passing:
            cruise = PASS_SPEED
        horizon = max(1., remaining / max(4., min(cruise, speed)) + .6)
        rear_target, front_limit = 0., cruise + 3.
        # 시작 전에 최소 조향 거리와 마지막 경로 표본까지 남아 있어야 한다.
        blocked = self.follow is None and not self.right and w.s + self.length >= FIRST_LIMIT
        pass_slow = False
        for ahead, side, other in traffic:
            # 차선 경계를 넘은 뒤에도 목표 차로 뒤차를 계속 추적한다.
            target_lane = arrived or side > (.2 if self.follow else 1.5)
            # 처음부터 나란한 정차차나 이미 뒤로 멀어지는 서행차만 지나간다.
            # 앞차에 양보하다 나란해진 경우에는 다시 앞지르지 않는다.
            opening = self.passing and speed - other >= 3.
            if opening and ahead < -2.5:
                continue
            if target_lane and not arrived and (other < 2.5 or opening):
                if ahead <= -5.5 or (ahead < -3.5 and speed-other >= 4.):
                    continue
                beside = ahead < 2.4 and other < (.05 if self.passing else .5)
                if self.follow is None and not self.yielding and speed > other and (beside or ahead < 0):
                    pass_slow = True
                    continue
                if self.follow is None and ahead < self.length + STOPPED_GAP:
                    blocked = True
            if ahead >= 0:
                headway = 8. if other < 2.5 else 10.
                front_limit = min(front_limit, max(0., other + .45*(ahead-headway)))
                if target_lane and ahead < 7.5 + max(0., speed-other)**2 / 8:
                    blocked = True
            elif target_lane:
                # 직선 가속은 1.5m/s까지만 반영하고, 합류가 끝날 때까지 중심 간 9m를 남긴다.
                closing = max(0., other - min(speed + (1.5 if self.right else 0.), cruise))
                if -ahead < (9. if self.follow else 14.) or -ahead - closing*horizon < 9.:
                    blocked = True
                rear_target = max(rear_target, other + (8.+ahead)/horizon)
        # 아직 원래 차로 안이면 위험해진 변경을 취소하고 뒤차를 먼저 보낸다.
        offset = p.distance(w.transform.location)
        if (blocked or pass_slow) and not arrived and (self.follow is None or offset < .85):
            self.follow = None
            # 변경을 취소하고 제동할 때 먼 점을 보면 경계선에서 멈출 수 있다.
            aim = w.next(2. if offset > .1 else 6.)[0].transform.location
            self.wait.path = [(aim.x, aim.y)]
            steer = self.wait.steer(p.x, p.y, tf.rotation.yaw, speed)
            # 양보할 때는 원래 차로에 정지해 남은 합류 거리를 보존한다.
            rolling = PASS_SPEED if self.passing and pass_slow and not blocked else 0.
            self.passing = pass_slow and not blocked
            self.yielding = blocked
            throttle, brake = self.wait.pedals(min(rolling, front_limit), speed)
            if blocked and not self.right:
                brake = 1.
            actor.apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))
            return False
        if self.follow is None:
            self.start(w)
        # 짧은 곡선에서 먼 목표점을 바라보면 경로 끝을 지나서야 중심에 들어온다.
        look_speed = min(speed, .5*self.length) if self.length < 10 else speed
        steer = self.follow.steer(p.x, p.y, tf.rotation.yaw, look_speed)
        if self.follow.i >= self.length and arrived and offset < .75:
            return True
        # 경계를 넘은 뒤 급히 반대 방향으로 꺾지 않고 앞차 여유 안에서 뒤차와 속도를 맞춘다.
        target = min(front_limit, max(cruise, rear_target))
        throttle, brake = self.follow.pedals(target, speed)
        actor.apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))
        return False
