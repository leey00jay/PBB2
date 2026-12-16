from collections import deque
from dataclasses import dataclass
import math
from statistics import median


def seconds(stamp):
    return stamp.sec + 1e-9*stamp.nanosec


def heading(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.z*q.z+q.y*q.y))


@dataclass(frozen=True)
class Pose:
    stamp: float
    x: float
    y: float
    yaw: float
    speed: float

    def rotate(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c*x-s*y, s*x+c*y

    def world(self, x, y):
        dx, dy = self.rotate(x, y)
        return self.x+dx, self.y+dy


class PoseHistory:
    def __init__(self):
        self.samples = deque()

    def add(self, pose):
        if self.samples and pose.stamp < self.samples[-1].stamp:
            return
        if self.samples and pose.stamp == self.samples[-1].stamp:
            self.samples.pop()
        self.samples.append(pose)
        while self.samples[0].stamp < pose.stamp-2.:
            self.samples.popleft()

    def stopped(self, duration=1., speed_limit=.1):
        # 판단 틱 대신 실제 위치 표본으로 정지 시간을 잰다. 두 틱 넘게 비면 다시 센다.
        if not self.samples:
            return False
        end = last = self.samples[-1].stamp
        for pose in reversed(self.samples):
            if pose.speed >= speed_limit or last-pose.stamp > .1+1e-7:
                return False
            if end-pose.stamp >= duration-1e-7:
                return True
            last = pose.stamp
        return False

    def at(self, stamp):
        after = None
        for before in reversed(self.samples):
            if abs(stamp-before.stamp) <= 1e-7:
                return before
            if before.stamp < stamp:
                if after is None or after.stamp-before.stamp >= .5:
                    return None
                f = (stamp-before.stamp)/(after.stamp-before.stamp)
                yaw = before.yaw + f*math.remainder(after.yaw-before.yaw, 2*math.pi)
                return Pose(stamp, before.x+f*(after.x-before.x),
                            before.y+f*(after.y-before.y), yaw,
                            before.speed+f*(after.speed-before.speed))
            after = before
        return None


def lane_available(lane, now):
    """유효한 카메라 관측인지 확인한다. 지도와 합성할지는 따로 판단한다."""
    if not (lane.valid and lane.header.frame_id == 'base_link' and lane.source == 'camera'
            and 0. <= lane.confidence <= 1 and len(lane.centerline) >= 5
            and -1e-6 <= now-seconds(lane.header.stamp) <= .35):
        return False
    last = 0.
    for p in lane.centerline:
        if not (math.isfinite(p.x) and math.isfinite(p.y) and p.x > last):
            return False
        last = p.x
    return True


def lane_shift(lane, history, route, s, now):
    """촬영 당시의 지도 중심 대비 오차. 미사용은 None, 일치는 0."""
    if not lane_available(lane, now) or lane.confidence < .45 or route.road(s).junction:
        return None
    stamp = seconds(lane.header.stamp)
    pose = history.at(stamp)
    if pose is None:
        return None
    offsets = []
    for p in lane.centerline:
        if p.x <= 22.:
            x, y = pose.world(p.x, p.y)
            u, d = route.project(x, y, s, ahead=25.)
            if not route.road(u).junction and abs(d) <= 1.5:
                offsets.append(d)
    if len(offsets) < 3:
        return None
    return min(.5, max(-.5, median(offsets)*lane.confidence*.55))
