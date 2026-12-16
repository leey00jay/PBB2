"""급정거와 역주행 경고의 시작·유지·종료 시각."""
import pytest

from pbb_planning.planner import Mode, Plan, Planner
from samples import obstacle, step, straight


def test_half_second_brake_has_three_seconds_of_hazards():
    # 실제 제동 해제 대기(1.5초)와 분리해 0.5초만 급정거하는 계획을 넣는다.
    p = Planner(straight(), 30)
    step(p)
    for i in range(62):
        braking = i < 10
        a = (Plan(Mode.EMERGENCY_BRAKE, 'OBSTACLE_BRAKE', emergency=True, hazards=True)
             if braking else Plan(Mode.FOLLOW, 'FOLLOW', speed=8.))
        p.apply_warnings(a, 10.+.05*i)
        assert a.hazards == (i < 60)
        assert a.emergency == braking and not a.horn


def test_clear_after_half_second_without_rear_and_new_brake():
    p = Planner(straight(), 30)
    for i in range(112):
        objects = [obstacle(7.)] if i < 10 or i == 50 else []
        a = step(p, i*.05, objects=objects)
        assert a.emergency == (i < 40 or 50 <= i <= 80)
        assert a.hazards == (i < 110)
        assert not a.horn and not a.turn_signal


def test_long_brake_and_standstill_keep_hazards_until_moving():
    p = Planner(straight(), 30)
    for i in range(110):
        a = step(p, i*.05, speed=0., objects=[obstacle(2.)] if i < 70 else [])
        assert a.hazards and a.emergency == (i < 100)
    assert not step(p, 5.5, speed=1.).hazards


@pytest.mark.parametrize('speed,first', [(8., 'ONCOMING_YIELD'), (12., 'ONCOMING_AVOID')])
def test_one_horn_from_first_confirmed_reaction(speed, first):
    p = Planner(straight(length=200, shoulder=2.635), 50)
    for i in range(66):
        # 한 번의 회피 중 추적 번호가 바뀌어도 경적을 연장하지 않는다.
        car = obstacle(65.-.45*i, vx=-9., track=10 if i < 25 else 11)
        a = step(p, .05*i, speed=speed, objects=[car])
        if i == 2:
            assert a.reason == first
        assert a.horn == (2 <= i < 52)
        if i >= 2:
            assert a.hazards and not a.turn_signal


def test_oncoming_loss_reapproach_and_different_vehicle():
    p = Planner(straight(length=200), 30)
    for start, track, warn in [(0., 17, True), (3., 17, False), (6., 18, True)]:
        for i in range(60):
            cars = [obstacle(60.-.45*i, vx=-9., track=track)] if i < 3 else []
            a = step(p, start+.05*i, objects=cars)
            if i == 2:
                assert a.reason == 'ONCOMING_YIELD'
            assert a.horn == (warn and 2 <= i < 52)
        assert p.oncoming_since is None


def test_pedestrian_horn_survives_end_of_oncoming_horn():
    p = Planner(straight(length=200), 30)
    for i in range(3):
        step(p, .05*i, objects=[obstacle(60.-.45*i, vx=-9.)])
    a = step(p, 2.6, objects=[obstacle(6., kind=2, track=3)])
    assert a.reason == 'OBSTACLE_BRAKE' and a.horn and a.hazards
    assert not step(p, 2.65).horn
