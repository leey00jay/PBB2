"""교차로와 정지선 대기 중 차선이 사라질 때의 지도 주행."""
from pbb_planning.planner import Mode, Planner
from pbb_planning.route import Road, Signal
from samples import step, straight


def crossing():
    route = straight(length=220)
    route.roads[40:81] = [Road(junction=True)]*41
    route.signals = [Signal('1', 40., route.point(40.))]
    return Planner(route, 50)


def test_green_departure_and_crossing_without_lane():
    p = crossing()
    # 빨간불에 정지한 동안 차선 소실이 1초를 넘는다.
    for i in range(30):
        plan = step(p, i*.05, x=36.8, speed=0., lane_valid=False, color=1)
        assert plan.reason == 'RED_LIGHT' and not plan.speed
    for i in range(90):
        x = 36.8+i*.5
        plan = step(p, 1.5+i*.05, x=x, speed=min(i*.1, 10.), lane_valid=False, color=3)
        assert plan.reason == 'FOLLOW' and plan.mode == Mode.FOLLOW
        assert plan.source == 'map' and plan.speed == 50/3.6
    # 출구 직후의 차선 관측도 경로에 섞지 않는다.
    assert step(p, 6., x=83.).source == 'map'
    assert step(p, 6.05, x=83.1).source == 'fused'

    # 실제 첫 교차로 끝처럼 결빙 감속 시작점이 출구 0.5m 전인 경우.
    p = crossing()
    p.route.ice_zone = (80., 120., 30/3.6)
    overlap = step(p, x=80.2, lane_valid=False)
    assert overlap.reason == 'FOLLOW' and overlap.source == 'map'
    assert overlap.speed == 30/3.6
    assert step(p, .05, x=80.6, lane_valid=False).reason == 'ICE_CAUTION'


def test_lane_loss_before_stop_line_and_reset_on_entry():
    p = crossing()
    for i in range(22):
        plan = step(p, i*.05, x=35.9, lane_valid=False, color=3)
        if i <= 20:
            assert plan.reason == 'FOLLOW'
    assert plan.reason == 'LANE_LOST' and plan.speed == 20/3.6
    inside = step(p, 1.1, x=36., lane_valid=False, color=3)
    assert inside.reason == 'FOLLOW' and inside.speed == 50/3.6
    assert inside.source == 'map'


def test_lane_loss_timer_restarts_beyond_unsignalled_exit():
    p = crossing()
    p.route.signals = []
    # 교차로 끝은 s=80.5, 출구 여유는 s=83.0까지다.
    for i in range(41):
        assert step(p, i*.05, x=63.+.5*i, lane_valid=False).reason == 'FOLLOW'
    for i in range(22):
        plan = step(p, 2.05+i*.05, x=83.5+i*.5, lane_valid=False)
        if i <= 20:
            assert plan.reason == 'FOLLOW' and plan.speed == 50/3.6
    assert plan.reason == 'LANE_LOST' and plan.speed == 20/3.6
