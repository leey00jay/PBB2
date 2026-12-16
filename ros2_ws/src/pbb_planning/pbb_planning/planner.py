from dataclasses import dataclass, replace
from collections import deque
from enum import IntEnum
import math

from .following import Following
from .observations import Pose, PoseHistory, lane_available, lane_shift, seconds
from .maneuver import Shift, approach_speed, near_stop, shoulder_shift, stop_goal
from .signals import Lights
from .traffic import (FAST_SPEED_MPS, RETURN_LENGTHS, boxes, clear, distant_fragments,
                      find_space, pull_over_limit, return_clear, shoulder_free,
                      stationary_edges, stopping_distance, urgent)


SHORT_ENTRY_M = 8.
# 최대 관측 75m + 차체 통과 6m를 30km/h로 주행하는 시간에 추적 유실 여유 0.6초.
PASS_WAIT_S = 10.5
# 제어의 HazardHold가 소등 요청 후에도 이 시간 동안 방향지시등을 가린다.
HAZARD_HOLD_S = 1.
RETURN_GRACE_S = .5
BRAKE_HAZARDS_S = 3.
ONCOMING_HORN_S = 2.5


class TurnSignal(IntEnum):
    NONE = 0
    LEFT = 1
    RIGHT = 2


class Mode(IntEnum):
    STOP = 0
    FOLLOW = 1
    CAUTIOUS = 2
    YIELD = 3
    AVOID = 4
    EMERGENCY_BRAKE = 5
    MINIMAL_RISK_STOP = 6


@dataclass
class Plan:
    mode: Mode
    reason: str
    speed: float = 0.
    path: tuple | list = ()
    source: str = 'none'
    stop: tuple | None = None
    emergency: bool = False
    hazards: bool = False
    horn: bool = False
    turn_signal: TurnSignal = TurnSignal.NONE


class Planner:
    def __init__(self, route, normal_kmh, map_only=False, *, return_signal_s=2.):
        if not 0 < normal_kmh <= 50.4:
            raise ValueError('정상 속도 범위 오류')
        if (type(return_signal_s) not in (int, float)
                or not 0. < return_signal_s <= PASS_WAIT_S-HAZARD_HOLD_S):
            raise ValueError('복귀 방향지시등 대기 시간 오류')
        self.return_signal_s = return_signal_s
        self.reset_return_notice()
        self.route = route
        self.normal_kmh = normal_kmh
        self.map_only = map_only
        self.s = None
        self.history = PoseHistory()
        self.perception = None
        self.scans = deque(maxlen=12)
        self.lane_vehicles = deque(maxlen=8)
        self.waited = False
        self.wait_since = None
        self.edge_history = deque(maxlen=11)
        self.stable_edges = set()
        self.last_time = None
        self.lights = Lights()
        self.following = Following()
        self.braking = False
        self.brake_hazards_until = None
        self.was_obstacle_brake = False
        self.oncoming_horn_until = -math.inf
        self.warned_episode = None
        self.warned_tracks = set()
        self.hazard_objects = []
        self.brake_speed = 0.
        self.empty_since = None
        self.failed = False
        self.parked = False
        self.fragment_stamp = None
        self.blocked_stamp = None
        self.clear_scans = deque(maxlen=12)
        self.shift = None
        self.goal = None
        self.oncoming_ticks = deque(maxlen=3)
        self.oncoming_since = None
        self.last_seen = None
        self.track = None
        self.passed = False
        self.no_space = False
        self.returning = False
        self.shift_departed = False
        self.cautious = False
        self.lost_since = None
        self.good_since = None
        self.scan_stamp = None
        self.reselection_scan = -math.inf
        self.reset_reselection()

    def reset_reselection(self):
        self.reselecting = False
        self.replacement = None
        self.replacement_since = None
        self.replacement_samples = 0

    def on_pose(self, pose):
        self.history.add(pose)

    def on_perception(self, msg):
        if self.perception and seconds(msg.header.stamp) < seconds(self.perception.header.stamp):
            return
        self.perception = msg
        self.scans.append(msg.obstacles)

    def plan(self, mode, reason, speed=0., stop=None, *, offset=None, fused=False,
             hazards=False, horn=False, emergency=False, signal=None):
        path = self.route.path(self.s, self.pose.speed, offset)
        # 경로 d는 오른쪽이 양수다. 차선 중앙 보정과 곡선 추종은 차로 이동이 아니다.
        if hazards or emergency:
            signal = TurnSignal.NONE
        elif signal is None and isinstance(offset, Shift):
            move = offset.distance if offset.back is None else -offset.distance
            if move:
                signal = TurnSignal.RIGHT if move > 0. else TurnSignal.LEFT
        return Plan(mode, reason, min(self.limit, speed), path, 'fused' if fused else 'map',
                    stop, emergency, hazards, horn, signal or TurnSignal.NONE)

    def reset_return_notice(self):
        self.return_ready_since = None
        self.return_signal_since = None
        self.return_failed_since = None

    def step(self, now):
        if self.last_time is not None and now-self.last_time > .1+1e-7:
            self.reset_return_notice()
        plan = self._step(now)
        # 입력 단절이나 급제동 등으로 등화가 실제로 바뀌면 예고를 다시 시작한다.
        if plan.reason not in ('RETURN_PREP', 'RETURN_SIGNAL'):
            self.reset_return_notice()
        self.apply_warnings(plan, now)
        return plan

    def apply_warnings(self, plan, now):
        # 급정거 시작부터 센다. 제동이 풀려도 정차 중이면 출발까지 유지한다.
        braking = plan.reason == 'OBSTACLE_BRAKE'
        if braking and not self.was_obstacle_brake:
            self.brake_hazards_until = now+BRAKE_HAZARDS_S
        self.was_obstacle_brake = braking
        if self.brake_hazards_until is not None:
            if (braking or now < self.brake_hazards_until-1e-7
                    or (self.pose.speed < .05 and plan.reason != 'RETURN_PREP')):
                plan.hazards = True
                plan.turn_signal = TurnSignal.NONE
            else:
                self.brake_hazards_until = None

        # 양보→회피나 추적 번호 변경은 한 번의 반응이다. 같은 차의 재접근도 제외한다.
        if plan.reason.startswith('ONCOMING_'):
            if self.warned_episode != self.oncoming_since and self.track not in self.warned_tracks:
                self.oncoming_horn_until = now+ONCOMING_HORN_S
            self.warned_episode = self.oncoming_since
            self.warned_tracks.add(self.track)
        if now < self.oncoming_horn_until-1e-7:
            plan.horn = True

    def _step(self, now):
        self.hazard_objects = []
        if self.last_time is not None and now < self.last_time-1e-6:
            self.__init__(self.route, self.normal_kmh, self.map_only,
                          return_signal_s=self.return_signal_s)
        # 입력이 끊기거나 제동 등으로 역주행 검사를 건너뛴 틱도 연속성을 끊는다.
        if self.last_time is not None and now-self.last_time > .05+1e-7:
            self.oncoming_ticks.clear()
        self.oncoming_ticks.append(None)
        self.last_time = now
        pose = self.history.samples[-1] if self.history.samples else None
        if not pose or not -.1 <= now-pose.stamp < .5-1e-8:
            self.empty_since = None
            self.good_since = None
            self.reset_reselection()
            return Plan(Mode.STOP, 'ODOMETRY_STALE', hazards=True)
        self.pose = pose
        self.s, self.d = self.route.project(pose.x, pose.y, self.s, yaw=pose.yaw)
        # 위치 발행이 잠시 늦으면 현재 계획의 시작 거리만 등속으로 보상한다.
        # 관측 변환은 계속 원래 자세 기록을 쓰고 0.5초부터는 정지한다.
        self.s = min(self.route.length, self.s + pose.speed*max(0., now-pose.stamp))
        self.limit = self.route.speed(self.s, pose.speed, self.normal_kmh)
        if self.shift and (abs(self.d) >= .4 or abs(self.route_heading_error()) >= math.radians(5.)):
            self.shift_departed = True
        if self.map_only:
            return self.follow(None)
        msg = self.perception
        if (not msg or msg.header.frame_id != 'base_link'
                or not -.1 <= now-seconds(msg.header.stamp) < .5-1e-8):
            self.empty_since = None
            self.good_since = None
            self.reset_reselection()
            return self.plan(Mode.STOP, 'PERCEPTION_STALE', hazards=True)
        health = {a.sensor_name: a.status for a in msg.sensors}
        if self.route.near_junction(self.s):
            # 교차로는 지도 경로를 쓴다. 출구 여유를 지나서부터 차선 소실 시간을 잰다.
            available = False
            self.lost_since = self.good_since = None
            self.cautious = False
        else:
            available = health.get('front_camera', 1) == 1 and lane_available(msg.lane, now)
            self.update_lane(now, msg.lane if available else None)
        if health.get('front_camera') == 3 and not self.failed:
            self.failed = True
            if self.returning:
                self.parked = True
        array = msg.obstacles
        # 위치보다 먼저 온 관측은 보관하고, 자세가 확보된 마지막 스캔을 원시각으로 사용.
        if array.valid and seconds(array.header.stamp) > pose.stamp+1e-6:
            array = next((a for a in reversed(self.scans)
                          if seconds(a.header.stamp) <= pose.stamp+1e-6), array)
        objects = boxes(array, self.history, self.route, self.s, now)
        if health.get('lidar') == 3 or objects is None:
            self.empty_since = None
            self.reset_reselection()
            if self.failed:
                self.parked = True
                return self.plan(Mode.MINIMAL_RISK_STOP, 'BOTH_FAILED', hazards=True)
            return self.plan(Mode.STOP, 'LIDAR_UNAVAILABLE', hazards=True)
        self.scan_stamp = seconds(array.header.stamp)
        if not self.lane_vehicles or self.scan_stamp > self.lane_vehicles[-1][0]:
            ids = {b.track for b in objects if b.kind == 1 and b.s > self.s and abs(b.d) < 1.8}
            self.lane_vehicles.append((self.scan_stamp, ids))
        # 제동으로 속도가 줄어도 통로가 갑자기 비었다고 판단하지 않는다.
        check_speed = max(pose.speed, self.brake_speed)
        self.stable_edges = stationary_edges(self.edge_history, objects, self.scan_stamp, now,
                                             self.s, self.d)
        if self.shift or self.oncoming_since is not None:
            self.stable_edges.clear()
        hits = urgent(objects, self.s, self.d, check_speed, self.shift, self.route,
                      self.scans, self.stable_edges)
        # 현재 차로는 안전하나 폐기할 미래 경로만 막힌 정지 상태에서는
        # 최대제동을 유지하면서 새 접근·정차·복귀 경로의 확인을 진행한다.
        if hits or self.braking:
            if (self.reselection_ready(objects, check_speed)
                    and (self.reselecting or not clear(objects, self.shift, self.s, self.goal))):
                if self.reselect_space(objects, now):
                    hits = urgent(objects, self.s, self.d, check_speed, self.shift)
            else:
                self.reset_reselection()
        # 대체 경로 검사까지 마친 뒤 실제 제동에 쓴 상자만 기록한다.
        self.hazard_objects = hits
        if hits:
            self.braking = True
            self.brake_speed = check_speed
            self.empty_since = None
        elif self.braking:
            if self.empty_since is None:
                self.empty_since = now
            self.braking = now-self.empty_since < 1.5-1e-8
        if self.braking:
            return self.plan(Mode.EMERGENCY_BRAKE, 'OBSTACLE_BRAKE', emergency=True, hazards=True,
                             horn=any(b.kind in (2, 3) for b in hits), offset=self.shift)
        self.brake_speed = 0.
        if self.failed:
            self.reset_reselection()
            return self.pull_over(objects)
        if not self.shift and self.oncoming_since is None:
            self.following.observe(self.route, objects, self.scan_stamp, now, self.s)
        else:
            self.following.vehicle = None
        avoidance = self.avoid(objects, now)
        if avoidance:
            return avoidance
        decision = self.lights.check(self.route, self.s, pose.speed, msg.traffic_light,
                                     now, self.limit, self.history.stopped())
        if decision:
            plan = self.plan(Mode.STOP, *decision)
        else:
            offset = lane_shift(msg.lane, self.history, self.route, self.s, now) if available else None
            plan = self.follow(offset)
        return self.follow_traffic(plan, now)

    def follow_traffic(self, plan, now):
        car = self.following.vehicle
        # 결빙 주의 구간이 교차로 끝과 겹쳐도 지도 정속 제한은 유지한다.
        steady = plan.mode in (Mode.FOLLOW, Mode.CAUTIOUS) and self.route.ice_caution(self.s)
        target, stop_s = self.following.limit(self.s, self.pose.speed, now, plan.speed,
                                              steady=steady)
        if not car or not plan.speed:
            return plan
        # 신호 상태는 매 틱 갱신한다. 제어가 실제로 세울 원점 위치끼리 비교한다.
        if plan.stop:
            line, _ = self.route.project(*plan.stop[:2], self.s, ahead=55.)
            if line-3.2 <= car.stop_s:
                return plan
        if stop_s is not None:
            plan.mode = Mode.YIELD
            plan.stop = self.route.point(stop_s+.8)
        elif target >= plan.speed:
            return plan
        plan.speed = target
        if stop_s is not None or not plan.stop:
            plan.reason = 'CROSS_TRAFFIC' if car.crossing else 'FOLLOW_CAR'
        return plan

    def update_lane(self, now, lane):
        if lane is None:
            self.good_since = None
            if self.lost_since is None:
                self.lost_since = now
            elif now-self.lost_since > 1.+1e-7:
                self.cautious = True
            return
        self.lost_since = None
        if self.cautious:
            # 같은 영상을 여러 틱 받는 것만으로는 회복하지 않는다.
            stamp = seconds(lane.header.stamp)
            if self.good_since is None:
                self.good_since = stamp
            elif stamp-self.good_since >= .3-1e-7:
                self.cautious = False
                self.good_since = None

    def follow(self, offset):
        if self.limit <= 0.:
            return self.plan(Mode.STOP, 'ROUTE_END', stop=self.route.point(self.route.length))
        if self.route.ice_caution(self.s) and not self.route.road(self.s).junction:
            return self.plan(Mode.CAUTIOUS, 'ICE_CAUTION', self.limit,
                             offset=None if offset is None else lambda u: offset,
                             fused=offset is not None)
        mode = Mode.CAUTIOUS if self.cautious else Mode.FOLLOW
        return self.plan(mode, 'LANE_LOST' if self.cautious else 'FOLLOW',
                         20/3.6 if self.cautious else self.limit,
                         offset=None if offset is None else lambda u: offset,
                         fused=offset is not None)

    def shorten_pull_over(self, objects):
        shift = self.shift
        goal = pull_over_limit(objects, shift, self.goal)
        if goal < self.goal and shift.high_speed_entry:
            goal -= .4  # 고속 진입은 정지 오차 여유를 더 둔다.
        # 고속 진입 중 평행 구간이 5m 이상 남으면 2m/s²까지 허용한다.
        # 그 외에는 제어의 1.1m/s² 접근 감속과 명령 지연 4틱을 남긴다.
        decel = 2. if shift.high_speed_entry and goal-shift.end >= 5. else 1.1
        v = self.pose.speed
        if (goal >= self.goal or goal < shift.end
                or goal-self.s < v*v/(2*decel)+.2*v+.8):
            return False
        if any((b.kind in (2, 3) or b.vs or b.vd or b.s-b.half_length <= shift.end)
               and not clear([b], shift, self.s, self.goal) for b in objects):
            return False
        # 목표만 당겨 평행 구간이 사라지면 진입 초기에 한해 같은 시작점에서
        # 저속 8m 곡선을 검사한다. 이미 차로를 벗어난 뒤에는 곡선을 바꾸지 않는다.
        if (goal-shift.end < 5. and not self.shift_departed and v <= 16/3.6
                and abs(self.d) < .4 and abs(self.route_heading_error()) < math.radians(5.)
                and shift.distance >= self.route.road(goal).width/2+1.1):
            short = replace(shift, end=shift.start+SHORT_ENTRY_M)
            if abs(short(self.s)-self.d) < .4 and goal-short.end >= 5.:
                shift = short
        if (goal-shift.end < .8 or not clear(objects, shift, self.s, goal)
                or urgent(objects, self.s, self.d, v, shift)):
            return False
        self.shift, self.goal = shift, goal
        self.fragment_stamp = None
        self.clear_scans.clear()
        return True

    def pull_over_path(self, objects):
        if self.shift and clear(objects, self.shift, self.s, self.goal):
            # 통로 검사를 통과해도 정지 후 앞범퍼 여유가 부족할 수 있다.
            if (self.shift.high_speed_entry
                    and pull_over_limit(objects, self.shift, self.goal) < self.goal):
                return self.shorten_pull_over(objects)
            self.fragment_stamp = None
            return True
        # 횡이동 전에는 현재 관측만으로도 안전한 대체 경로가 있으면 먼저 택한다.
        if not self.shift or (self.s < self.shift.start and not self.shift_departed
                              and abs(self.d) < .4 and abs(self.route_heading_error()) < math.radians(5.)):
            space = find_space(self.route, objects, self.s, False, self.pose.speed)
            if space and not urgent(objects, self.s, self.d, self.pose.speed, space[0]):
                self.shift, self.goal = space
                self.fragment_stamp = None
                self.clear_scans.clear()
                return True
        if not self.shift:
            # 장애물 없이도 경로가 없으면 그 자리에서 정지한다.
            self.parked = not find_space(self.route, [], self.s, False, self.pose.speed)
            return False
        if self.shorten_pull_over(objects):
            return True
        # 대안이 없을 때만 먼 조각 한 장을 보류한다. 같은 스캔은 새 증거가 아니다.
        if (self.blocked_stamp is None and self.fragment_stamp in (None, self.scan_stamp)
                and self.last_time-self.scan_stamp <= .1+1e-7
                and distant_fragments(objects, self.shift, self.s, self.goal, self.pose.speed)):
            self.fragment_stamp = self.scan_stamp
            return True
        return False

    def pull_over_ready(self, objects):
        if not self.pull_over_path(objects):
            if self.blocked_stamp is None or self.scan_stamp > self.blocked_stamp:
                self.blocked_stamp = self.scan_stamp
            self.clear_scans.clear()
            return False
        if self.blocked_stamp is None:
            return True
        # 한 장만 비거나 같은 스캔을 반복한 경우에는 다시 움직이지 않는다.
        scans = self.clear_scans
        if self.scan_stamp <= self.blocked_stamp or self.last_time-self.scan_stamp > .1+1e-7:
            return False
        if scans and self.scan_stamp-scans[-1] > .1+1e-7:
            scans.clear()
        if not scans or self.scan_stamp > scans[-1]:
            scans.append(self.scan_stamp)
        if len(scans) < 4 or scans[-1]-scans[0] < .3-1e-7:
            return False
        self.blocked_stamp = None
        return True

    def pull_over(self, objects):
        mode = Mode.MINIMAL_RISK_STOP
        if self.parked or not self.pull_over_ready(objects):
            if not self.parked:
                return self.plan(mode, 'SHOULDER_BLOCKED', hazards=True, offset=self.shift)
            return self.plan(mode, 'CAMERA_FAILED_STOP', hazards=True, offset=self.shift,
                             stop=stop_goal(self.route, self.goal, self.shift) if self.shift else None)
        settled = abs(self.d-self.shift.distance) < .5 and self.history.stopped()
        # 짧은 곡선에서는 2m/s로 제한하고 정지 직전 제동 지연에 대비해 일찍 감속한다.
        short = self.shift.end-self.shift.start <= SHORT_ENTRY_M+1e-8
        speed = approach_speed(2. if short else 15/3.6, self.goal-self.s, .8, settled,
                               decel=.8 if short else 1.5)
        if not speed:
            self.parked = True
        return self.plan(mode, 'CAMERA_FAILED_PULL_OVER' if speed else 'CAMERA_FAILED_STOP',
                         speed, stop_goal(self.route, self.goal, self.shift),
                         hazards=True, offset=self.shift)

    def return_path(self, objects, *, from_stop=False):
        # 정차 오차를 포함한 실제 위치에서 다시 검사한다. 막힌 경우 다음 틱에 재시도.
        # 대기 종료 시 갓길 목표에 덜 붙어 있으면 실제 멈춘 횡위치에서 복귀한다.
        distance = min(self.d, self.shift.distance) if from_stop else self.shift.distance
        for length in RETURN_LENGTHS:
            end = self.s+length
            # 고속 회피 뒤에는 다음 정지선 앞에서 복귀 후 감속할 자리도 남긴다.
            reserve = 0.
            if self.shift.high_speed_entry and length > RETURN_LENGTHS[-1]:
                reserve = 6. if length == RETURN_LENGTHS[0] else 2.5
            if end > self.route.length or any(self.s < l.s < end+3.2+reserve for l in self.route.signals):
                continue
            back = shoulder_shift(self.route, self.shift.start, self.shift.end, self.s,
                                  distance, back=self.s, back_length=length)
            if back and back.distance == distance and return_clear(objects, back):
                return replace(back, high_speed_entry=self.shift.high_speed_entry)
        return None

    def return_plan(self, objects):
        speed = 2. if self.shift.back_length < RETURN_LENGTHS[0] else 15/3.6
        # 고속 진입 뒤 10m 복귀는 예고 후에도 10초 안에 정렬할 여유를 둔다.
        # 곡선 끝 너머로 제동 거리만큼 갓길과 차로가 모두 비어 있어야 한다.
        if self.shift.high_speed_entry and self.shift.back_length == 10.:
            end = self.shift.back+self.shift.back_length
            reserve = end+stopping_distance(2.5)
            if (reserve <= self.route.length and shoulder_free(objects, self.shift.distance, end, reserve)
                    and clear(objects, self.shift, end, reserve)
                    and not any(end < light.s < reserve+3.2 for light in self.route.signals)):
                speed = 2.5
        return self.plan(Mode.AVOID, 'RETURN_LANE', speed, offset=self.shift)

    def return_wait(self):
        if self.return_signal_since is None:
            return self.plan(Mode.AVOID, 'RETURN_PREP', offset=self.shift, signal=TurnSignal.NONE)
        return self.plan(Mode.AVOID, 'RETURN_SIGNAL', offset=self.shift, signal=TurnSignal.LEFT)

    def hold_return(self, now):
        # 일시적인 검사 실패는 현재 등화만 유지한다. 단계 전환이나 출발은 하지 않는다.
        if self.return_ready_since is None:
            return None
        if self.return_failed_since is None:
            self.return_failed_since = now
        if now-self.return_failed_since > RETURN_GRACE_S+1e-7:
            return None
        return self.return_wait()

    def prepare_return(self, now, objects, back, can_leave):
        # 출발 전까지 갓길 정지 경로를 유지한다. 복귀 경로는 매 틱 다시 검사한다.
        self.return_failed_since = None
        if self.return_ready_since is None:
            self.return_ready_since = now
        if now-self.return_ready_since < HAZARD_HOLD_S-1e-7:
            return self.return_wait()
        if self.return_signal_since is None:
            self.return_signal_since = now
        if not can_leave or now-self.return_signal_since < self.return_signal_s-1e-7:
            return self.return_wait()
        self.shift = back
        self.returning = True
        return self.return_plan(objects)

    def confirmed_oncoming(self, candidates, now):
        # 자차가 전진한 만큼의 간격 감소를 제외한다. 관측 지연 보상으로 생긴
        # 가상의 접근도 빼기 위해 매번 관측 시각의 지도 s로 되돌려 비교한다.
        ticks = self.oncoming_ticks
        age = now-self.scan_stamp
        positions = {b.track: b.s-age*b.vs for b in candidates}
        ticks[-1] = self.scan_stamp, positions
        if len(ticks) < 3 or None in ticks:
            return []
        first, initial = ticks[0]
        dt = self.scan_stamp-first
        if dt < .04:
            return []
        # 같은 추적이 연속 3틱이고 실제 접근량이 보고 속도의 0.5~2배여야 한다.
        return [b for b in candidates if b.track in initial and b.track in ticks[1][1]
                and -.5*b.vs*dt <= initial[b.track]-positions[b.track] <= -2*b.vs*dt+1e-7]

    def rear_observations(self, objects):
        """뒤차 후보가 없으면 0, 첫 관측이면 1, 같은 번호가 연속 접근하면 2."""
        candidates = {b.track for b in objects if b.kind == 1 and b.vs > 0. and abs(b.d) < 1.8
                      and self.s-b.s <= 100. and b.bumper_gap(self.s) <= 0.}
        if not candidates:
            return 0
        # 한 스캔을 재사용한 두 틱은 한 장이다. 중복 번호는 이력에서 제외된다.
        if len(self.edge_history) >= 2:
            t, previous = self.edge_history[-2]
            stamp, current = self.edge_history[-1]
            if stamp == self.scan_stamp and stamp-t <= .15+1e-7:
                for track in candidates:
                    a, b = previous.get(track), current.get(track)
                    if a and b and a.kind == b.kind == 1 and a.vs > 0. and b.vs > 0.:
                        return 2
        return 1

    def approach_during_wait(self, objects):
        # 대기 만료 시 새로 접근하는 차도 보호한다. 한 장의 음수 속도만으로
        # 대기를 갱신하지 않고, 최근 위치가 제자리라면 복귀 경로를 검사한다.
        for b in objects:
            if b.kind != 1 or abs(b.d) >= 1.8 or not 0. < b.s-self.s <= 75.:
                continue
            samples = [(t, row.s) for t, scan in self.edge_history
                       if 0. <= self.scan_stamp-t <= .5+1e-7
                       and (row := scan.get(b.track)) and row.kind == 1]
            if len(samples) < 2 or samples[-1][0]-samples[0][0] < .2-1e-7:
                if b.vs < -1.:
                    return True
            elif samples[0][1]-samples[-1][1] >= .5*(samples[-1][0]-samples[0][0]):
                return True
        return False

    def avoid(self, objects, now):
        if self.returning:
            self.reset_reselection()
            if abs(self.d) < .4 and abs(self.route_heading_error()) < math.radians(5.):
                self.returning = self.passed = False
                self.wait_since = None
                self.shift_departed = False
                self.shift = self.goal = self.oncoming_since = self.track = None
            else:
                if not clear(objects, self.shift, self.s, self.shift.back+self.shift.back_length):
                    if (self.pose.speed < .25 and abs(self.s-self.shift.back) < .4
                            and abs(self.d-self.shift.distance) < .4):
                        back = self.return_path(objects)
                        if back:
                            self.shift = back
                            return self.return_plan(objects)
                    return self.plan(Mode.AVOID, 'SHOULDER_BLOCKED', hazards=True, offset=self.shift)
                return self.return_plan(objects)

        candidates = [b for b in objects if b.oncoming(self.s)]
        first_scan = self.scan_stamp
        if self.shift is None:
            lead = self.following.vehicle
            if lead:
                candidates = [b for b in candidates if b.track != lead.track]
            candidates = self.confirmed_oncoming(candidates, now)
            if candidates and self.oncoming_since is None:
                first_scan = self.oncoming_ticks[0][0]
        incoming = min(candidates, key=lambda b: b.s, default=None)
        if incoming:
            # 한 장의 역방향 속도로 앞서 확인한 통과까지 취소하지 않는다.
            if self.passed and (held := self.hold_return(now)):
                return held
            if self.oncoming_since is None:
                self.oncoming_since = now
            self.last_seen, self.track = now, incoming.track
            self.passed = False
        elif self.shift is None:
            if self.oncoming_since is None or now-self.last_seen > .6:
                self.oncoming_since = self.track = None
                self.no_space = False
                return None
            if self.no_space:
                return self.plan(Mode.YIELD, 'NO_SPACE', hazards=True)
            return self.plan(Mode.YIELD, 'ONCOMING_YIELD', 15/3.6, hazards=True)
        if self.shift is None:
            # 고속에서는 같은 차를 3틱 확인한 즉시 회피한다. 저속은 기존 추적 이력도 본다.
            known = any(0. < first_scan-stamp <= .3 and incoming.track in ids
                        for stamp, ids in self.lane_vehicles)
            if not known and self.pose.speed <= FAST_SPEED_MPS and now-self.oncoming_since < .25-1e-8:
                return self.plan(Mode.YIELD, 'ONCOMING_YIELD', 15/3.6, hazards=True)
            space = find_space(self.route, objects, self.s, True, self.pose.speed)
            self.no_space = space is None
            if not space:
                return self.plan(Mode.YIELD, 'NO_SPACE', hazards=True)
            candidate, self.goal = space
            # 복귀 경로는 정차 위치에서 다시 검사하고 통과 확인 뒤에만 내보낸다.
            self.shift = replace(candidate, back=None)
            self.waited = False
            self.wait_since = None
            self.shift_departed = False
        # 멀리 뒤에서 새로 생긴 다른 ID는 통과 증거가 아니다. 추적이 끊기면
        # 옆을 지나는 역방향 차를 다시 잡아 차체가 완전히 뒤로 갔는지 본다.
        if not incoming and not self.passed:
            tracked = next((b for b in objects if b.track == self.track), None)
            if tracked:
                self.passed = -30. <= tracked.s-self.s < -(tracked.half_length+3.)
            else:
                alongside = next((b for b in objects if b.kind == 1 and b.vs < -1.
                                  and abs(b.d) < 1.8 and -b.half_length-3. <= b.s-self.s <= 0.), None)
                if alongside:
                    self.track = alongside.track
        path_clear = clear(objects, self.shift, self.s, self.goal)
        before_entry = self.reselection_ready(objects, max(self.pose.speed, self.brake_speed))
        if before_entry and (self.reselecting or not path_clear):
            path_clear = self.reselect_space(objects, now)
        elif self.reselecting:
            self.reset_reselection()
        if not path_clear:
            if held := self.hold_return(now):
                return held
            return self.plan(Mode.AVOID, 'SHOULDER_BLOCKED', hazards=True, offset=self.shift)
        # 고속 진입은 조향 중 제동하지 않는다. 갓길 정렬 뒤 16km/h 미만에서
        # 바로 세워 차가 지나갈 때까지 기다리고 다음 정지선 앞 복귀 공간을 남긴다.
        if (self.shift.high_speed_entry and self.s >= self.shift.end
                and abs(self.d-self.shift.distance) < .2 and self.pose.speed <= 15/3.6
                and abs(self.route_heading_error()) < math.radians(4.)):
            self.goal = min(self.goal, self.s+.8)
        speed = approach_speed(15/3.6, self.goal-self.s, .8)
        # 역주행 대기는 기존대로 0.1m 일찍 제동한다.
        aligned = near_stop(self.goal-self.s, .8, extra=.1) and abs(self.d-self.shift.distance) < .5
        if aligned and self.pose.speed < .25:
            self.waited = True
        if (self.waited and aligned) or self.goal-self.s <= .8+1e-8:
            speed = 0.
        # 속도 명령 0만으로는 부족하다. 실제 정지 관측이 이어진 뒤에만 복귀한다.
        stopped = (not speed and self.wait_since is not None
                   and self.history.stopped(duration=.2, speed_limit=.05))
        if not speed and self.pose.speed < .25 and self.wait_since is None:
            self.wait_since = now
        # 추적 유실 때도 10.5초 상한 안에 소등과 예고를 마치되 만료 전 출발은 금지한다.
        waited = now-self.wait_since if self.wait_since is not None else 0.
        passed = self.passed and not incoming and aligned
        timeout_ready = (waited >= PASS_WAIT_S-HAZARD_HOLD_S-self.return_signal_s-1e-7
                         and self.s >= self.shift.end)
        # 급정거 비상등에 가려지는 시간은 왼쪽 예고 시간에 넣지 않는다.
        warning_done = self.brake_hazards_until is None or now >= self.brake_hazards_until-1e-7
        if (stopped and warning_done and (passed or timeout_ready)
                and not self.approach_during_wait(objects)):
            rear = self.rear_observations(objects)
            back = None if rear == 2 else self.return_path(objects, from_stop=not passed)
            expired = waited >= PASS_WAIT_S-1e-7
            if back:
                # 첫 장은 실패로 세지 않는다. 출발 시점에 처음 보이면 다음 관측까지 정지한다.
                return self.prepare_return(now, objects, back, not rear and (passed or expired))
            if expired and self.return_ready_since is None:
                return self.plan(Mode.AVOID, 'SHOULDER_BLOCKED', hazards=True, offset=self.shift)
        if held := self.hold_return(now):
            return held
        return self.plan(Mode.AVOID, 'ONCOMING_AVOID' if speed else 'WAIT_PASS',
                         speed, stop_goal(self.route, self.goal, self.shift), offset=self.shift, hazards=True)

    def route_heading_error(self):
        tx, ty = self.route.tangent[self.route.index(self.s)]
        angle = self.pose.yaw-math.atan2(ty, tx)
        return math.atan2(math.sin(angle), math.cos(angle))

    def reselection_ready(self, objects, check_speed):
        if (self.shift is None or self.goal is None or self.failed or self.parked
                or self.returning or self.passed or self.shift_departed
                or self.pose.speed >= .25 or abs(self.d) >= .4
                or abs(self.route_heading_error()) >= math.radians(5.)):
            return False
        # 차체 현재 위치와 현재 차로의 예측 위험은 기존 여유로 검사한다.
        return (clear(objects, lambda _: self.d, self.s, self.s)
                and not urgent(objects, self.s, self.d, check_speed, None))

    def replacement_clear(self, objects, candidate):
        return (return_clear(objects, candidate)
                and clear(objects, candidate, self.s, candidate.back)
                and not urgent(objects, self.s, self.d,
                               max(self.pose.speed, self.brake_speed), candidate))

    def reselect_space(self, objects, now):
        # 진입 전 정지 상태에서만 새 경로를 확인한다. 잠깐 빈 한 장으로 출발하지 않는다.
        self.reselecting = True
        if self.scan_stamp <= self.reselection_scan:
            return False
        self.reselection_scan = self.scan_stamp
        if self.replacement:
            candidate, _ = self.replacement
            if not self.replacement_clear(objects, candidate):
                self.replacement = None
        if self.replacement is None:
            self.replacement = find_space(self.route, objects, self.s, True, self.pose.speed)
            if self.replacement and not self.replacement_clear(objects, self.replacement[0]):
                self.replacement = None
            self.replacement_since = now
            self.replacement_samples = 1
            return False
        self.replacement_samples += 1
        if self.replacement_samples < 4 or now-self.replacement_since < .3-1e-8:
            return False
        candidate, self.goal = self.replacement
        self.shift = replace(candidate, back=None)
        self.reset_reselection()
        return True
