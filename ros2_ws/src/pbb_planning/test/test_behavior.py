import json
import math
from pathlib import Path

import pytest

from pbb_planning.hdmap import load_route
from pbb_planning.planner import Mode, Planner, Pose
from pbb_planning.route import Signal
from samples import obstacle, perception, step, straight


@pytest.mark.parametrize('kind', range(5))
def test_brake_precedence(kind):
    planner = Planner(straight(), 30)
    plan = step(planner, camera=3, objects=[obstacle(7, kind=kind), obstacle(-80)])
    assert plan.emergency and plan.hazards and plan.speed == 0.
    assert plan.mode == Mode.EMERGENCY_BRAKE and plan.horn == (kind in (2, 3))


@pytest.mark.parametrize('kind', range(5))
def test_obstacle_brake_warns_without_rear_vehicle(kind):
    planner = Planner(straight(), 30)
    first = step(planner, objects=[obstacle(7., kind=kind)])
    assert first.reason == 'OBSTACLE_BRAKE' and first.emergency and first.hazards
    assert first.speed == 0. and first.horn == (kind in (2, 3))
    # 위험물이 사라져도 제동을 유지하는 동안 비상등은 계속 켜 둔다.
    for i in range(1, 31):
        held = step(planner, i*.05)
        assert held.reason == 'OBSTACLE_BRAKE' and held.emergency and held.hazards
        assert not held.horn and not held.turn_signal
    resumed = step(planner, 1.55)
    assert resumed.mode == Mode.FOLLOW and not resumed.emergency and resumed.hazards
    assert step(planner, 2.95).hazards
    assert not step(planner, 3.).hazards


def test_crossing_and_rear():
    planner = Planner(straight(), 30)
    person = obstacle(8., -3., vy=2., kind=2, valid=False)
    assert not step(planner, objects=[person]).emergency
    person.velocity_valid = True
    p = step(planner, .05, objects=[person, obstacle(-40., 3.)])
    assert p.horn and p.emergency and p.hazards
    assert step(planner, .1, objects=[obstacle(-100.)]).hazards
    assert step(planner, .15, objects=[obstacle(-100.1)]).hazards
    assert step(planner, 1.55).emergency
    assert step(planner, 1.6).mode == Mode.FOLLOW


def test_observation_pose_and_invalid_lidar():
    planner = Planner(straight(), 30)
    planner.on_pose(Pose(.1, 5., 0., 0., 8.))
    planner.on_pose(Pose(.3, 6.6, 0., 0., 8.))
    # 촬영 시각에는 14m 앞, 현재는 12.4m 앞
    msg = perception(.1, [obstacle(14.)])
    planner.on_perception(msg)
    assert planner.step(.3).emergency
    msg.obstacles.valid = False
    assert planner.step(.35).reason == 'LIDAR_UNAVAILABLE'
    assert step(planner, .4, camera=3, lidar=3).reason == 'BOTH_FAILED'
    assert step(planner, .45).speed == 0.


def test_parked_rows_and_oncoming():
    planner = Planner(straight(), 30)
    cars = [obstacle(x, y) for x in (5, 12, 20, 28, 36) for y in (-2.9, 3.5)]
    assert step(planner, objects=cars).reason == 'FOLLOW'
    assert step(planner, .1, objects=[obstacle(40., vx=3.)]).reason == 'FOLLOW'

    def incoming(t):
        return obstacle(50.-5.*t, vx=-5.)

    for t in (.2, .25):
        assert step(planner, t, objects=cars+[incoming(t)]).reason == 'FOLLOW'
    assert step(planner, .3, objects=cars+[incoming(.3)]).mode == Mode.YIELD
    for t in (.35, .4, .45):
        p = step(planner, t, objects=cars+[incoming(t)])
    assert p.hazards and p.reason == 'NO_SPACE' and p.speed == 0.
    p = step(planner, .5, objects=[incoming(.5)])
    assert p.mode == Mode.AVOID and p.stop[1] < -2.5
    p = step(planner, .55, objects=[incoming(.55), obstacle(20., -2.8)])
    assert p.reason == 'SHOULDER_BLOCKED' and not p.speed


def test_lights():
    route = straight()
    route.signals = [Signal('1', 40., route.point(40.))]
    planner = Planner(route, 30)
    assert step(planner, color=1, light_id='2').mode == Mode.FOLLOW
    p = step(planner, .1, color=2)
    assert p.reason == 'YELLOW_LIGHT' and p.stop == (40., 0., 0.) and p.speed > 0.
    assert step(planner, .5, color=3, image_time=.1).reason == 'LIGHT_UNKNOWN'
    assert step(planner, .6, color=3).mode == Mode.FOLLOW
    p = step(Planner(route, 30), x=33., color=2)
    assert p.mode == Mode.FOLLOW
    assert step(Planner(route, 30), x=33.).reason == 'LIGHT_UNKNOWN'
    assert step(Planner(route, 30), x=37., color=1).speed == 0.


def test_no_data_and_reset():
    p = Planner(straight(), 30)
    assert p.step(.05).reason == 'ODOMETRY_STALE'
    p.on_pose(Pose(.1, 0., 0., 0., 0.))
    assert p.step(.1).reason == 'PERCEPTION_STALE'
    assert step(p, .2).mode == Mode.FOLLOW
    assert p.step(.7).reason == 'ODOMETRY_STALE'
    p.on_pose(Pose(.7, 0., 0., 0., 0.))
    assert p.step(.7).reason == 'PERCEPTION_STALE'
    assert p.step(0.).reason == 'ODOMETRY_STALE'


def test_world_route():
    config = Path(__file__).resolve().parents[4] / 'config'
    route = load_route(config, json.loads((config/'planning.json').read_text())['xodr'])
    lights = json.loads((config/'traffic_lights.json').read_text())['lights']
    assert len(route.signals) == len(lights) > 0
    for l in route.signals:
        raw = next(a for a in lights if a['opendrive_id'] == l.signal_id)
        assert abs(l.s-raw['route_s_stop_line']) < 1.
        p = Planner(route, 30)
        x, y, _ = route.point(l.s-15.)
        p.on_pose(Pose(1., x, y, math.atan2(*route.tangent[route.index(l.s-15.)][::-1]), 8.))
        p.on_perception(perception(1., color=1, light_id=l.signal_id))
        plan = p.step(1.)
        assert plan.mode == Mode.STOP and plan.stop == l.point
    planner = Planner(route, 30, map_only=True)
    for i, (x, y) in enumerate(route.xy):
        yaw = math.atan2(*route.tangent[route.index(route.s[i])][::-1])
        planner.on_pose(Pose(i*.05, x, y, yaw, 8.))
        plan = planner.step(i*.05)
        assert abs(planner.s-route.s[i]) < .01
        assert math.dist(plan.path[0][:2], (x, y)) <= 1.
    print('world', len(route.s), route.length, [(l.signal_id, round(l.s, 3)) for l in route.signals])


def test_health_and_caution():
    planner = Planner(straight(), 30)
    weak = step(planner, confidence=.2)
    assert weak.reason == 'FOLLOW' and weak.source == 'map' and weak.speed == 30/3.6
    assert step(planner, .05, confidence=.45).source == 'fused'
    assert step(planner, .7, image_time=.3).source == 'map'
    plan = step(planner, .75, camera=3)
    assert plan.hazards and plan.source == 'map' and plan.mode == Mode.MINIMAL_RISK_STOP
    assert plan.stop[1] == pytest.approx(-2.65) and plan.speed == pytest.approx(15/3.6)
    assert step(planner, .8).mode == Mode.MINIMAL_RISK_STOP


def test_lane_loss_and_recovery():
    planner = Planner(straight(), 30)
    for i in range(22):
        p = step(planner, i*.05, lane_valid=False)
        assert p.source == 'map'
        if i <= 20:
            assert p.mode == Mode.FOLLOW and p.speed == 30/3.6
        else:
            assert p.mode == Mode.CAUTIOUS and p.reason == 'LANE_LOST' and p.speed == 20/3.6
    for i in range(7):
        assert step(planner, 1.1+i*.05, image_time=1.1).reason == 'LANE_LOST'
    assert step(planner, 1.45, lane_valid=False).reason == 'LANE_LOST'
    for i in range(7):
        p = step(planner, 1.5+i*.05, confidence=.2)
        assert p.source == 'map' and p.reason == ('LANE_LOST' if i < 6 else 'FOLLOW')


def test_lane_loss_during_red_and_interrupted_invalid_periods():
    route = straight()
    route.signals = [Signal('1', 40., route.point(40.))]
    planner = Planner(route, 30)
    for i in range(22):
        assert step(planner, i*.05, color=1, camera=2).reason == 'RED_LIGHT'
    assert step(planner, 1.1, color=3, camera=2).reason == 'LANE_LOST'
    planner = Planner(straight(), 30)
    for i in range(65):
        assert step(planner, i*.05, lane_valid=i%21==20, confidence=.1).reason == 'FOLLOW'


def test_approach_distant_space():
    planner = Planner(straight(length=150), 30)
    cars = [obstacle(i, -2.8, track=10+i) for i in range(4, 35, 6)]

    def observe(t):
        return step(planner, t, objects=cars+[obstacle(75.-4.2*t, vx=-4.2)])

    for t in (0., .05):
        assert observe(t).mode not in (Mode.YIELD, Mode.AVOID)
    assert observe(.1).mode == Mode.YIELD
    for t in (.15, .2, .25):
        approach = observe(t)
    assert approach.mode == Mode.AVOID and approach.hazards
    assert 40. < approach.stop[0]-5. <= 60.
    assert approach.speed == pytest.approx(15/3.6)
    print('distant', approach.stop[0]-5., approach.speed*3.6)


def test_signal_source_is_not_a_decision_input():
    route = straight()
    route.signals = [Signal('1', 35., route.point(35.))]
    plans = []
    for source in ('camera', 'v2x'):
        planner = Planner(route, 30)
        planner.on_pose(Pose(.5, 6., 0., 0., 8.))
        msg = perception(.5, color=1)
        msg.traffic_light.source = source
        planner.on_perception(msg)
        plans.append(planner.step(.5))
    assert plans[0] == plans[1] and plans[0].reason == 'RED_LIGHT'


def test_prediction_with_separate_occupancy_times():
    # 자차가 통과한 뒤에야 뒤쪽으로 들어오는 경우와 같은 위치에서 만나는 경우
    later = obstacle(1., -5., vy=4., kind=2)
    assert not step(Planner(straight(), 30), objects=[later]).emergency
    simultaneous = obstacle(8., -5., vy=4., kind=2)
    assert step(Planner(straight(), 30), objects=[simultaneous]).emergency
    occupied = obstacle(8., -1., vy=4., kind=2)
    assert step(Planner(straight(), 30), objects=[occupied]).emergency


def test_pedestrian_early_brake_and_track_change():
    # 작은 갓길 반사와 차로 경계를 실제로 걸친 관측을 구별한다.
    fragment = obstacle(19., -2., kind=2, valid=False)
    fragment.size_m.y = .15
    assert not step(Planner(straight(), 30), objects=[fragment]).emergency
    for side in (-1, 1):
        person = obstacle(19., side*2., kind=2, valid=False)
        p = step(Planner(straight(), 30), objects=[person])
        assert p.emergency and p.horn and p.hazards
        planner = Planner(straight(), 30)
        step(planner, objects=[obstacle(19., side*3.)])
        assert not step(planner, .05, objects=[person]).emergency
        person.pose.position.y = side*1.7
        assert step(planner, .1, objects=[person]).horn
        # 분류가 바뀌었어도 기존 근거리 예측 위험은 항상 유효하다.
        other = Planner(straight(), 30)
        step(other, objects=[obstacle(8., side*3.)])
        near = obstacle(8., side*3., vy=-side*2., kind=2)
        assert step(other, .05, objects=[near]).horn


def test_pull_over_short_shoulder_fallback():
    # 감속 후 진입할 긴 갓길이 없으면 남은 정차 가능 구간을 사용한다.
    planner = Planner(straight(length=36), 30)
    plan = step(planner, speed=30/3.6, camera=3)
    assert plan.mode == Mode.MINIMAL_RISK_STOP and plan.speed == 15/3.6
    assert 30. <= plan.stop[0] <= 33.4 and plan.hazards
