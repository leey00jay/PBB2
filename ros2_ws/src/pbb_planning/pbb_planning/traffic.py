"""라이다 상자를 경로의 진행·횡 방향으로 변환하고 통로 점유를 검사한다."""
from dataclasses import dataclass, replace
import math
from statistics import median

from .observations import heading, seconds
from .maneuver import shoulder_shift


@dataclass(frozen=True)
class Box:
    track: int
    kind: int
    s: float
    d: float
    half_length: float
    half_width: float
    vs: float
    vd: float
    thin: bool = False

    def bumper_gap(self, s):
        return self.s-s-2.5-self.half_length

    def oncoming(self, s):
        # 정지한 앞차의 약 2m/s 오차와 실제 역주행(8~11m/s)을 구분한다.
        return (self.kind == 1 and self.vs <= -4. and 0 < self.s-s <= 75.
                and abs(self.d) < 1.8)


def boxes(array, history, route, s, now):
    stamp = seconds(array.header.stamp)
    pose = history.at(stamp)
    age = now-stamp
    if (not array.valid or array.source != 'lidar' or array.header.frame_id != 'base_link'
            or pose is None or not -1e-6 <= age < .5-1e-8):
        return None
    result = []
    for item in array.obstacles:
        p, size = item.pose.position, item.size_m
        vx, vy = (pose.rotate(item.velocity_mps.x, item.velocity_mps.y)
                  if item.velocity_valid else (0., 0.))
        yaw = pose.yaw+heading(item.pose.orientation)
        if not (all(map(math.isfinite, (p.x, p.y, size.x, size.y, vx, vy, yaw)))
                and min(size.x, size.y) > 0):
            return None
        x, y = pose.world(p.x, p.y)
        x, y = x+age*vx, y+age*vy
        u, d = route.project(x, y, s, 110., 110.)
        tx, ty = route.tangent[route.index(u)]
        if u == 0. or u == route.length:
            px, py, _ = route.point(u)
            u += (x-px)*tx + (y-py)*ty
        angle = yaw-math.atan2(ty, tx)
        c, a = abs(math.cos(angle)), abs(math.sin(angle))
        result.append(Box(item.track_id, item.classification, float(u), d,
                          .5*(c*size.x+a*size.y), .5*(a*size.x+c*size.y),
                          float(tx*vx+ty*vy), float(ty*vx-tx*vy),
                          min(size.x, size.y) <= .2 and max(size.x, size.y) <= 1.5))
    return result


def pedestrian_entry(b, route, scans, gap, stopping):
    edge = route.road(b.s).width/2
    if abs(b.d) <= edge:
        return True
    touches = abs(b.d)-b.half_width <= edge
    # 정지 거리 밖에서도 1초 내 차체 통로로 향하는 횡단은 미리 제동한다.
    entering = (gap > stopping and b.d*b.vd < 0.
                and abs(b.d)-abs(b.vd) <= 1.2+b.half_width)
    if not (touches or entering):
        return False
    # 직전 차량의 조각이 같은 ID의 보행자로 바뀌면 차로 밖 조기 예측만 보류한다.
    # 기존 차체 통로 및 점유 시간 검사는 분류 이력과 무관하게 아래에서 계속한다.
    return not any(o.track_id == b.track and o.classification == 1
                   for scan in scans if scan.valid for o in scan.obstacles)


@dataclass(frozen=True)
class SideSample:
    s: float
    edge: float
    half_width: float
    half_length: float
    kind: int
    vs: float


def parallel_vehicle(track, b, check_edge):
    """옆 속도만 안쪽을 가리키고 관측 위치는 따라오지 않는 동방향 차량."""
    edges = [row.edge for _, row in track]
    if any(edge*b.d <= 0. or abs(edge) <= 1.2 for edge in edges):
        return False
    widths = [row.half_width for _, row in track]
    centers = [abs(edge)+width for edge, width in zip(edges, widths)]
    # 한 장의 상자 튐을 빼고 최근 0.5초의 양 끝에서 중심과 안쪽 면을 비교한다.
    inner = list(map(abs, edges))
    for distances in (centers, inner):
        if median(distances[:3])-median(distances[-3:]) >= .15:
            return False
    # 직전보다 반폭이 한 번에 20cm 이상 커진 경우 한 장 더 본다.
    # 이력 길이와 한 틱(0.55초) 안에 통로에 닿을 수 있으면 기다리지 않는다.
    if widths[-1]-widths[-2] >= .2 and abs(b.d)-b.half_width > 1.2+.55*abs(b.vd):
        return True
    # 막 시작한 끼어들기는 긴 구간의 중앙값에 아직 안 보인다.
    for i in (-2, -3):
        elapsed = track[-1][0]-track[i][0]
        # 느린 합류도 놓치지 않도록 속도로 예상한 이동의 절반과 4cm 중 작은 값.
        threshold = min(.04, .5*abs(b.vd)*elapsed)
        # 나란히 달릴 때는 옆면이 짧게 잡혀 중심만 수 cm 움직일 수 있다.
        # 같은 관측 쌍에서 통로 쪽 면도 함께 접근했는지 본다.
        if centers[i]-centers[-1] >= threshold and (
                not check_edge or inner[i]-inner[-1] >= threshold):
            return False
    return True


def stationary_edges(history, objects, stamp, now, ego_s=None, ego_d=0.):
    """관측 시각으로 되돌린 상자 이력으로 옆 차와 정차 차량의 진입을 확인한다."""
    if not history or stamp > history[-1][0]:
        age = now-stamp
        sample = {}
        for b in objects:
            if b.kind not in (0, 1):
                continue
            # 한 스캔의 중복 번호는 이동 근거로 쓰지 않는다.
            if b.track in sample:
                sample[b.track] = None
                continue
            d = b.d-age*b.vd
            edge = d-math.copysign(b.half_width, d)
            sample[b.track] = SideSample(b.s-age*b.vs, edge, b.half_width, b.half_length, b.kind, b.vs)
        history.append((stamp, sample))
    stable = set()
    for b in objects:
        if b.kind != 1 or b.vs <= -1. or b.d*b.vd >= 0.:
            continue
        moving = b.vs >= 1.
        # 이동 차량은 가속·감속 중 길이가 짧게 관측된 상자도 포함한다.
        track = [(t, row) for t, scan in history if 0. <= stamp-t <= .5+1e-7
                 and (row := scan.get(b.track))
                 and (row.kind == 1 if moving else row.half_length >= 1.5)]
        if (len(track) < 6 or track[-1][0] != stamp or stamp-track[0][0] < .3-1e-7
                or any(y[0]-x[0] > .15+1e-7 for x, y in zip(track, track[1:]))):
            continue
        if moving:
            # 앞차와 0.55초 이내 진입 예측은 기존의 중심 이동만으로도 제동한다.
            alongside = (ego_s is not None and b.bumper_gap(ego_s) <= 0.
                         and b.s+b.half_length >= ego_s)
            clearance = min(abs(b.d), abs(b.d-ego_d))-b.half_width-1.2
            if parallel_vehicle(track, b, alongside and clearance > .55*abs(b.vd)):
                stable.add(b.track)
            continue
        positions, edges, widths = zip(*((r.s, r.edge, r.half_width) for _, r in track))
        # 폭 변화로 중심이 옮겨진 경우만. 실제 안쪽 이동·차체 통로 점유는 제외한다.
        if (max(positions)-min(positions) <= .5 and max(widths)-min(widths) >= .15
                and max(edges)-min(edges) <= .25 and min(map(abs, edges)) > 1.4
                and abs(edges[-1]) >= abs(median(edges))-.08):
            stable.add(b.track)
    return stable


def stopping_distance(speed):
    return .25*speed + speed**2/10 + 2.


def urgent(objects, s, d, speed, offset, route=None, scans=(), stable=()):
    # 범퍼에서 상자 앞면까지. 횡방향은 현재와 1초 예측 사이를 모두 검사.
    stopping = stopping_distance(speed)
    hits = []
    for b in objects:
        gap = b.bumper_gap(s)
        if b.s+b.half_length < s:
            continue
        # 보행자는 가림 뒤 첫 관측에 속도가 없어도 차로 경계부터 보호한다.
        # 정지 거리 앞 1.5초분은 횡단 속도 변화에 대비한 여유다.
        if (b.kind == 2 and route is not None and offset is None
                and gap <= stopping+1.5*speed
                and pedestrian_entry(b, route, scans, gap, stopping)):
            hits.append(b)
            continue
        if gap > stopping:
            continue
        # 상자와 차체가 종방향으로 겹칠 때의 통로만 본다.
        # 현재 횡위치를 먼 앞쪽까지 연장하면 복귀 중 옆 주차차에 오제동한다.
        left = max(s, s+gap)
        right = max(left, b.s+b.half_length+2.5)
        centers = [offset(left), offset(right)] if offset else [0.]
        if gap <= 0.:
            centers.append(d)
        margin = 1.2+b.half_width
        lo, hi = min(centers)-margin, max(centers)+margin
        if lo <= b.d <= hi:
            hits.append(b)
            continue
        # 통로 밖 물체는 자차가 이미 지나친 뒤에 진입하거나 그 전에
        # 통과할 수도 있다. 두 축의 점유 시간 구간이 겹치는지 검사한다.
        if abs(b.vd) < 1e-6 or (offset is None and b.track in stable and b.kind == 1):
            continue
        entry, leave = sorted(((lo-b.d)/b.vd, (hi-b.d)/b.vd))
        if entry > 1. or leave < 0.:
            continue
        relative = speed-b.vs
        near, far = gap, b.s-s+b.half_length+2.5
        if abs(relative) < 1e-6:
            if near <= 0. <= far:
                hits.append(b)
            continue
        reach, past = sorted((near/relative, far/relative))
        if max(0., entry, reach) <= min(leave, past):
            hits.append(b)
    return hits


def rear_near(objects, s, d):
    return any(0 < s-b.s <= 100. and abs(b.d-d) <= 1.8 for b in objects)


def clear(objects, shift, start, end):
    # 이동 구간에서 자차 앞뒤 2.5m와 추가 여유 0.4m를 포함한다.
    for b in objects:
        lo = max(start, b.s-b.half_length-2.9)
        hi = min(end, b.s+b.half_length+2.9)
        if lo > hi:
            continue
        for i in range(math.ceil((hi-lo)*2)+1):
            if abs(shift(min(hi, lo+.5*i))-b.d) < 1.15+b.half_width:
                return False
    return True


def distant_fragments(objects, shift, start, end, speed):
    # 인지 상자 최소 두께(0.15~0.2m) 부근의 짧은 정지 조각만 한 장 더 본다.
    # 관측 지연 2틱과 다음 한 틱을 더 가도 긴급제동 거리 밖이어야 한다.
    reserve = stopping_distance(speed)+.15*speed
    for b in objects:
        if clear([b], shift, start, end):
            continue
        if (b.kind != 0 or not b.thin or b.vs or b.vd
                or b.s-start-b.half_length-2.5 <= reserve):
            return False
    return True


FAST_SPEED_MPS = 9.
RETURN_LENGTHS = (14., 10., 8.)


def pull_over_limit(objects, shift, goal):
    # 정지 때도 앞범퍼 2.5m + 긴급제동 여유 2m를 확보한다.
    # 목표 0.8m 전 정지와 관측 오차 0.3m를 반영하면 4m(통로 여유 2.9m + 1.1m).
    for b in objects:
        if b.kind in (2, 3) or b.vs or b.vd:
            continue
        near = b.s-b.half_length
        if near > shift.end and abs(b.d-shift.distance) < 1.2+b.half_width:
            goal = min(goal, near-4.)
    return goal


def shoulder_free(objects, distance, start, end):
    return not any(b.s+b.half_length+2.9 >= start and b.s-b.half_length-2.9 <= end
                   and abs(b.d-distance) < 1.15+b.half_width for b in objects)


def return_clear(objects, shift):
    # 상자가 조금 커져도 복귀 말미에 걸리지 않도록 갓길에도 복귀 길이를 남긴다.
    end = shift.back+shift.back_length
    # 15km/h 복귀 끝에 다음 주차차가 제동 거리 안이면 저속 곡선을 택한다.
    reserve = stopping_distance(15/3.6)-.4 if shift.back_length == RETURN_LENGTHS[0] else 0.
    return (shoulder_free(objects, shift.distance, shift.back, end+reserve)
            and clear(objects, shift, shift.back, end))


def fast_avoid_space(route, objects, s, speed):
    # 고속에서는 빈 곳까지 직진해 기다릴 시간이 없다. 즉시 횡이동하고
    # 정렬·감속할 직선과 복귀 경로까지 같은 쪽 갓길에서 확보한다.
    length = max(18., 1.55*speed)
    # 2.5m/s² 감속 여유를 우선하고, 신호까지 짧으면 3m/s² 범위도 검사한다.
    first = math.ceil(max(length+5., speed**2/6+.15*speed+.8))
    preferred = math.ceil(max(first, speed**2/5+.25*speed+1.))
    for ahead in range(preferred, first-1, -1):
        goal = s+ahead
        back = goal-.8
        for back_length in RETURN_LENGTHS:
            end = back+back_length
            if any(s < light.s < end+3.2 for light in route.signals):
                continue
            # 고속 진입의 조향 지연으로 차체 모서리가 연석에 더 가까워진다.
            shift = shoulder_shift(route, s, s+length, back, desired=2.94,
                                   back=back, back_length=back_length)
            if (shift and shift.distance >= 2.8 and clear(objects, shift, s, back)
                    and return_clear(objects, shift)):
                return replace(shift, high_speed_entry=True), goal
    return None


def find_space(route, objects, s, returning, speed):
    # 감속할 거리, 차체 길이, 복귀할 공간까지 비어 있어야 한다.
    length = 14.
    # 정지 목표 0.8m 전까지 4m 이상 평행하게 진행해 조향을 풀 시간 확보.
    hold = 5.
    first = max(int(length+hold), math.ceil(speed**2/(4. if returning else 3.)+1.))
    if returning and speed > FAST_SPEED_MPS:
        return fast_avoid_space(route, objects, s, speed)
    fast_stop = not returning and speed > FAST_SPEED_MPS
    if fast_stop:
        # 고장 후 감속 거리와 옆 이동을 일부 겹친다. 제어 지연과 2.5m/s² 정지 거리.
        length, hold = 18., 17.
        first = math.ceil(max(length+hold, speed**2/5+.2*speed+1.))
    desired = 2.96 if fast_stop else 3.
    horizon = 60 if returning else (80 if fast_stop else 40)
    choices = range(first, horizon+1)
    if not returning:
        # 고속 진입은 2.3m/s² 감속, 저속은 15km/h까지 1.5m/s²로 감속한 뒤 진입한다.
        # 짧은 갓길만 남았다면 기존 정지 거리와 여유를 만족하는 후보도 확인한다.
        slow = max(0., (speed**2-(15/3.6)**2)/3.)
        preferred = (math.ceil(speed**2/4.6+.2*speed+1.) if fast_stop
                     else math.ceil(slow+length+hold))
        choices = sorted(choices, key=lambda ahead: ahead < preferred)
    fallback = None
    for ahead in choices:
        goal = s+ahead
        # 제어는 갓길 목표 0.8m 전에 멈춘다. 여기서 복귀해야 다음 주차차를 피한다.
        back = goal-.8 if returning else None
        for back_length in RETURN_LENGTHS if returning else (14.,):
            end = back+back_length if returning else goal
            if any(s < light.s < end+3.2 for light in route.signals):
                continue
            shift = shoulder_shift(route, goal-length-hold, goal-hold,
                                   back if returning else goal+2.6, desired, back=back,
                                   back_length=back_length)
            if shift is None or shift.distance < 2.6:
                continue
            if returning and not return_clear(objects, shift):
                continue
            if not clear(objects, shift, s, back if returning else goal):
                continue
            if not returning:
                # 조금 부족하면 후보 전체를 앞당긴다. 정지 물체 뒤로 건너뛰지 않는다.
                limit = pull_over_limit(objects, shift, goal)
                if limit < goal:
                    if limit < s+first:
                        continue
                    goal = limit
                    shift = shoulder_shift(route, goal-length-hold, goal-hold, goal+2.6, desired)
                    if (not shift or shift.distance < 2.6 or not clear(objects, shift, s, goal)
                            or pull_over_limit(objects, shift, goal) < goal):
                        continue
            # 부분 관측된 주차차 끝을 스치지 않도록 횡이동 시작부터 빈 자리를 우선한다.
            if fast_stop:
                return replace(shift, high_speed_entry=True), goal
            if not returning or shoulder_free(objects, shift.distance, shift.start, back):
                return shift, goal
            if fallback is None:
                fallback = shift, goal
            break
    return fallback
