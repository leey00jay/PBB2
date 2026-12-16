"""주변 차가 전혀 양보하지 않을 때의 빙판 우회. 지도와 20Hz 자전거 모형만 사용한다."""
import math
from itertools import product

import pytest

from pbb_world.evaluate import box_corners, box_gap
from pbb_world.ice_traffic import IceMerge, tm_gap
from pbb_world.route_build import load_map

carla = pytest.importorskip('carla')
MAP = load_map()
STARTS = ((1, -2, 76.5), (17, 1, 11.))
LARGE = (4.80, 2.17)


class Vehicle:
    def __init__(self, wp, speed):
        self.tf = wp.transform
        self.speed = speed

    def get_transform(self):
        return self.tf

    def get_velocity(self):
        return self.tf.get_forward_vector() * self.speed

    def apply_control(self, control):
        self.control = control

    def corners(self, size):
        p = self.tf.location
        return box_corners(p.x, p.y, math.radians(self.tf.rotation.yaw), *size)

    def step(self):
        c = self.control
        self.speed = max(0., self.speed + .05*(4.5*c.throttle - 9*c.brake - .3))
        yaw = math.radians(self.tf.rotation.yaw) + self.speed*math.tan(c.steer*1.15)*.05/2.65
        self.tf.rotation.yaw = math.degrees(yaw)
        self.tf.location.x += self.speed*math.cos(yaw)*.05
        self.tf.location.y += self.speed*math.sin(yaw)*.05


def simulate(start, speed, traffic, ticks=120, size=(4.193, 1.816)):
    """traffic은 시각별 (옆 차 진행 거리, 속도) 목록을 반환한다. 양보 모형을 적용하지 않는다."""
    w = MAP.get_waypoint_xodr(*start)
    target = w.get_left_lane() if start[0] == 1 else w.get_right_lane()
    vehicle = Vehicle(w, speed)
    merge = IceMerge(w)
    stopped = 0
    for i in range(ticks):
        others = []
        for dist, v in traffic(i*.05):
            if not -45 <= dist <= 75:
                continue
            wp = target.next(dist)[0] if dist > .01 else target.previous(-dist)[0] if dist < -.01 else target
            other = Vehicle(wp, v)
            assert box_gap(vehicle.corners(size), other.corners(size)) > .001, (start, speed, i, dist, v)
            others.append(other)
        w = MAP.get_waypoint(vehicle.tf.location)
        assert not w.is_junction
        stopped = stopped + 1 if vehicle.speed < .3 else 0
        assert stopped < 30*20
        if stopped:
            assert vehicle.tf.location.distance(w.transform.location) <= .8
        if start[0] == 1:
            assert w.s < 89.9, (i, w.s)
        if merge.drive(vehicle, vehicle, w, others, carla):
            if start[0] == 1:
                assert (w.road_id, w.lane_id) == (1, -1) and w.s < 89.9, w.s
            else:
                assert (w.road_id, w.lane_id) == (10, 2) and w.s > 65., w.s
            return i*.05
        vehicle.step()
    pytest.fail(f'합류 미완료 {start}, {speed}m/s')


@pytest.mark.parametrize('start', STARTS)
@pytest.mark.parametrize('speed', (5., 7., 9.))
@pytest.mark.parametrize('gap,other_speed', product((5., 8., 10., 12., 15., 18.), (8., 10., 12., 13.5)))
def test_non_yielding_rear(start, speed, gap, other_speed):
    simulate(start, speed, lambda t: [(t*other_speed-gap, other_speed)])


@pytest.mark.parametrize('start', STARTS)
def test_merge_monitors_acceleration_front_and_side(start):
    # 시작 후 0.25초에 뒤차가 가속한다. 앞차, 나란히 가는 차, 정차한 옆 차도 각각 확인한다.
    simulate(start, 5., lambda t: [(-16 + 6*t + max(0., t-.25)*6, 6. if t < .25 else 12.)])
    simulate(start, 9., lambda t: [(8 + 5*t, 5.)], ticks=180)
    simulate(start, 7., lambda t: [(7*t, 7.)])
    simulate(start, 5., lambda t: [(0., 0.)])


@pytest.mark.parametrize('start', STARTS)
def test_long_queue_passes_before_merge(start):
    # 20대가 1.2초 간격으로 통과한다. 대열 사이로 억지 진입하지 않고 끝에서 합류한다.
    duration = simulate(start, 5., lambda t: [(10*t-12*i, 10.) for i in range(20)], ticks=660)
    assert duration > 22.8


@pytest.mark.parametrize('start', STARTS)
def test_tm_change_reserves_gap_during_delay(start):
    w = MAP.get_waypoint_xodr(*start)
    right = start[0] == 17
    target = w.get_right_lane() if right else w.get_left_lane()
    vehicle = Vehicle(w, 5.)
    rear = Vehicle(target.previous(25.)[0], 13.)
    assert not tm_gap(w, vehicle, right, [rear])
    rear.speed = 4.
    assert tm_gap(w, vehicle, right, [rear])


@pytest.mark.parametrize('start', STARTS)
@pytest.mark.parametrize('speed', (5., 7., 9.))
@pytest.mark.parametrize('ahead', (5, 8, 10, 12, 15, 18, 20, 25))
@pytest.mark.parametrize('delay,accel', product((1., 2., 3., 10., 20.), (1.5, 3.)))
def test_stopped_neighbor_restarts(start, speed, ahead, delay, accel):
    def traffic(t):
        elapsed = max(0., t-delay)
        ramp = min(elapsed, 8./accel)
        return [(ahead + .5*accel*ramp**2 + 8.*(elapsed-ramp), accel*ramp)]

    simulate(start, speed, traffic, ticks=1000, size=LARGE)


@pytest.mark.parametrize('start', STARTS)
@pytest.mark.parametrize('speed', (5., 7., 9.))
def test_permanently_blocked_waits_in_original_lane(start, speed):
    w = MAP.get_waypoint_xodr(*start)
    target = w.get_left_lane() if start[0] == 1 else w.get_right_lane()
    vehicle, other = Vehicle(w, speed), Vehicle(target.next(10.)[0], 0.)
    merge = IceMerge(w)
    for i in range(1000):
        w = MAP.get_waypoint(vehicle.tf.location)
        assert (w.road_id, w.lane_id) == start[:2]
        assert vehicle.tf.location.distance(w.transform.location) <= .8
        assert box_gap(vehicle.corners(LARGE), other.corners(LARGE)) > .001
        assert not merge.drive(vehicle, vehicle, w, [other], carla)
        assert merge.follow is None
        if i >= 40:
            assert vehicle.speed == 0.
        vehicle.step()


@pytest.mark.parametrize('gap,speed,jump', [(15., 5., 6.), (18., 7., 4.), (22., 8., 6.)])
def test_first_curve_has_room_after_cancel(gap, speed, jump):
    def traffic(t):
        return [(speed*t-gap + jump*max(0., t-.55), speed if t < .55 else speed+jump)]

    simulate(STARTS[0], 9., traffic, size=LARGE)
