"""갓길 차량의 보이는 폭이 바뀔 때 중심과 차로 쪽 옆면을 구분한다."""
import pytest

from pbb_planning.planner import Mode, Planner
from samples import obstacle, step, straight


def van(side, width, edge=1.7, inward=0., track=1):
    item = obstacle(9., side*(edge+width/2), vy=-side*inward, track=track)
    item.size_m.x, item.size_m.y = 5., width
    return item


def history(side=-1):
    planner = Planner(straight(), 30)
    for i in range(10):
        assert not step(planner, i*.05, objects=[van(side, 3.)]).emergency
    return planner


@pytest.mark.parametrize('side', [-1, 1])
def test_stationary_edge_and_real_motion(side):
    p = history(side)
    for i in range(10, 40):
        observed = van(side, 2. if i%2 == 0 else 3., inward=1. if i%2 == 0 else 0.)
        assert not step(p, i*.05, objects=[observed]).emergency
    # 동일 ID라도 실제 접근하는 옆면이면 통로 밖에서부터 예측 제동한다.
    moving = van(side, 2., edge=1.55, inward=1.)
    assert step(p, 2., objects=[moving]).emergency


def test_stable_edge_does_not_mask_other_risks():
    for item in (van(-1, 2., edge=1.1), van(-1, 3., inward=1.),
                 van(-1, 2., inward=1., track=2), obstacle(7., -1., kind=2)):
        result = step(history(), .5, objects=[item])
        assert result.emergency and result.speed == 0.
        if item.classification == 2:
            assert result.horn
    assert step(history(), 1.2, objects=[van(-1, 2., inward=1.)]).emergency
    p = Planner(straight(), 30)
    for _ in range(12):
        step(p, objects=[van(-1, 3.)])
    assert step(p, .4, objects=[van(-1, 2., inward=1.)]).emergency


def test_pull_over_reselects_only_before_shift():
    planner = Planner(straight(), 30)
    original = step(planner, camera=3, speed=30/3.6)
    assert original.speed > 0.
    # 1초 뒤 새 관측이 정지 목표를 가린다. 앞쪽 빈자리로 바꾼다.
    obj = obstacle(original.stop[0]-11., -2.7)
    updated = step(planner, 1., x=11., speed=4., camera=3, objects=[obj])
    assert updated.mode == Mode.MINIMAL_RISK_STOP and updated.hazards
    assert updated.stop[0] < original.stop[0]-5. and updated.speed == 15/3.6
    assert step(planner, 1.05, x=11.2, speed=4., camera=3).stop == updated.stop
    for x, d in ((11., -.5), (24., 0.)):
        p = Planner(straight(), 30)
        step(p, camera=3, speed=30/3.6)
        blocked = obstacle(original.stop[0]-x, -2.7)
        plan = step(p, 1., x=x, y=d, speed=4., camera=3, objects=[blocked])
        assert plan.reason == 'SHOULDER_BLOCKED' and plan.speed == 0. and plan.hazards


def test_pull_over_never_ignores_blocker():
    p = Planner(straight(), 30)
    step(p, camera=3, speed=30/3.6)
    full = [obstacle(x, -2.8, track=x) for x in range(5, 46, 5)]
    plan = step(p, 1., x=11., speed=4., camera=3, objects=full)
    assert plan.reason == 'SHOULDER_BLOCKED' and plan.speed == 0. and plan.hazards
