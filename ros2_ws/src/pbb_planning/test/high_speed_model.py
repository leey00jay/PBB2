"""20Hz 판단의 경로를 따르는 뒤축 자전거 모형. 제어 노드나 통신은 사용하지 않는다."""
from collections import deque
import math

from pbb_planning.planner import Mode, Planner, Pose
from samples import obstacle, perception

DT = .05


class Drive:
    def __init__(self, route, start, kmh, lag=2, coast=3.):
        self.route = route
        self.p = Planner(route, 50)
        self.x, self.y, _ = route.point(start)
        self.yaw = math.atan2(*route.tangent[route.index(start)][::-1])
        self.v = kmh/3.6
        self.queue = deque([(0., 0.)]*lag)
        self.coast = coast
        self.s, self.d = start, 0.
        self.lock_ticks = 0

    def box(self, s, d, vs=0., **kw):
        x, y, _ = self.route.point(s, d)
        tx, ty = self.route.tangent[self.route.index(s)]
        c, a = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x-self.x, y-self.y
        b = obstacle(dx*c+dy*a, dy*c-dx*a, vs*(tx*c+ty*a), vs*(ty*c-tx*a), **kw)
        angle = math.atan2(ty, tx)-self.yaw
        b.pose.orientation.z = math.sin(angle/2)
        b.pose.orientation.w = math.cos(angle/2)
        return b

    def plan(self, t, **kw):
        self.p.on_pose(Pose(t, self.x, self.y, self.yaw, self.v))
        self.p.on_perception(perception(t, **kw))
        return self.p.step(t)

    def move(self, plan):
        c, a, v = math.cos(self.yaw), math.sin(self.yaw), self.v
        k = 0.
        target = plan.speed
        if target:
            for px, py, _ in plan.path:
                dx, dy = px-self.x, py-self.y
                u, w = dx*c+dy*a+1.43, dy*c-dx*a
                if u > .2 and math.hypot(u, w) >= 3.+.5*v:
                    k = 2*w/(u*u+w*w)
                    break
            bound = min(math.tan(.4*1.22)/2.86, 2.5/v**2 if v > 5. else math.inf)
            k = max(-bound, min(bound, k))
        late = False
        if target and plan.stop:
            margin = 3.2 if plan.mode == Mode.STOP else .8
            left = (plan.stop[0]-self.x)*c+(plan.stop[1]-self.y)*a-margin
            target = min(target, math.sqrt(2.2*max(0., left)))
            if (left <= .15 and v <= 3/3.6) or (left <= .5 and v <= .2):
                target = 0.
            late = left > 0. and v*v > 5*left
        accel = min(2., max(-self.coast, (target-v)/DT))
        if late or not target:
            self.lock_ticks += int(v > 16/3.6)
            k = 0.
            accel = -12.
        self.queue.append((accel, k))
        acc, k = self.queue.popleft()
        new = max(0., v+acc*DT)
        ds = (v+new)*DT/2
        self.x += ds*(c-1.43*a*k)
        self.y += ds*(a+1.43*c*k)
        self.yaw += k*ds
        self.v = new
        self.s, self.d = self.route.project(self.x, self.y, self.s)

    def corners(self):
        c, a = math.cos(self.yaw), math.sin(self.yaw)
        for x in (-2.445, 2.445):
            for y in (-1.08, 1.08):
                s, d = self.route.project(self.x+c*x-a*y, self.y+a*x+c*y, self.s)
                road = self.route.road(s)
                yield min(d-road.width/2, road.width/2+road.shoulder-d)


def oncoming(route, other_kmh, ego=50., seen=61., start=299., lag=2, coast=3., trace=None, red=False):
    car = Drive(route, start, ego, lag, coast)
    first = passed = returned = goal = None
    minimum = math.inf
    peak = 0.
    reasons = set()
    lights = True
    for i in range(380):
        t = i*DT
        other = 375.-other_kmh*t/3.6
        delta = other-car.s
        obs = [car.box(other, 0., -other_kmh/3.6)] if -35. < delta <= seen else []
        if obs:
            obs[0].size_m.y = 2.
        plan = car.plan(t, objects=obs, color=1 if red else 3, light_id='943')
        reasons.add(plan.reason)
        if car.p.oncoming_since is not None:
            if plan.reason == 'RETURN_PREP':
                lights &= not plan.hazards and plan.turn_signal == 0 and not plan.speed
            elif plan.reason in ('RETURN_SIGNAL', 'RETURN_LANE'):
                lights &= not plan.hazards and plan.turn_signal == 1
            else:
                lights &= plan.hazards and plan.turn_signal == 0
            if first is None:
                first, goal = delta, car.p.goal
        # 직선에서 상대차 축에 투영한 자차 경계 상자로 간격의 하한을 계산한다.
        angle = car.p.route_heading_error()
        c, a = abs(math.cos(angle)), abs(math.sin(angle))
        dx = abs(delta)-2.25-2.445*c-1.08*a
        dy = abs(car.d)-1.-1.08*c-2.445*a
        minimum = min(minimum, math.hypot(max(0., dx), max(0., dy)))
        peak = max(peak, car.d)
        if delta < 0 and dx > 0 and passed is None:
            passed = t
        if trace is not None:
            trace.append((t, car.s, car.d, car.v, angle, delta, plan.reason, plan.speed, car.lock_ticks))
        if passed and 'RETURN_LANE' in reasons and not car.p.shift and returned is None:
            returned = t-passed
        if returned and (not red or (plan.reason == 'RED_LIGHT' and not car.v)):
            break
        car.move(plan)
    return (round(minimum, 3), round(returned, 3) if returned else None, round(peak, 3),
            car.lock_ticks, lights, round(first, 2) if first else None, goal, sorted(reasons))


def parking(route, ego=50., delay=1.15, lag=2, coast=3., pole=True, trace=None):
    car = Drive(route, 685.+ego*delay/3.6, ego, lag, coast)
    stopped = None
    reasons = set()
    goals = []
    for i in range(500):
        t = i*DT
        objects = []
        if pole and car.s >= 734.:
            post = car.box(752.42, 4.2, kind=0, valid=False)
            post.size_m.x, post.size_m.y = .22, 1.3
            objects.append(post)
        plan = car.plan(t, camera=3, objects=objects)
        assert plan.hazards and plan.source == 'map'
        reasons.add(plan.reason)
        if not goals or goals[-1] != car.p.goal:
            goals.append(car.p.goal)
        if trace is not None:
            trace.append((t, car.s, car.d, car.v, car.p.route_heading_error(), car.p.goal, plan.reason, plan.speed, car.lock_ticks))
        if not car.v and plan.reason == 'CAMERA_FAILED_STOP':
            if stopped is None:
                stopped = delay+t
            if delay+t-stopped >= 2.:
                break
        else:
            stopped = None
        car.move(plan)
    return (round(car.s, 3), round(car.d, 3), round(math.degrees(car.p.route_heading_error()), 3),
            round(min(car.corners()), 4), stopped, car.lock_ticks, goals, sorted(reasons))
