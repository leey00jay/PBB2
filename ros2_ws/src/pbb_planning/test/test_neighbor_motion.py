"""옆 차로 속도 오차와 실제 진입을 별도로 검증한다."""
from collections import deque
from dataclasses import replace

import pytest

from pbb_planning.planner import Planner
from pbb_planning.traffic import Box, stationary_edges, urgent
from samples import obstacle, step, straight


def scan(history, t, b, age=.05):
    # 관측 시각의 상자를 현재로 보상한 boxes()와 같은 형식.
    projected = replace(b, s=b.s+age*b.vs, d=b.d+age*b.vd)
    stable = stationary_edges(history, [projected], t, t+age)
    return projected, stable


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('gap,vs,vd', [(7., 5., 1.6), (-5.95, 12.5, 1.5)])
def test_speed_error_alone_does_not_trigger_braking(side, gap, vs, vd):
    history = deque(maxlen=11)
    b = Box(7, 1, gap+4.25, 3.5*side, 1.75, .95, vs, -side*vd)
    for i in range(15):
        ob, stable = scan(history, i*.05, replace(b, s=b.s+(i-14)*.05*vs))
    assert urgent([ob], 0., 0., 8.33, None) == [ob]
    assert not urgent([ob], 0., 0., 8.33, None, stable=stable)
    assert urgent([replace(ob, d=side*2.)], 0., 0., 8.33, None, stable=stable)


@pytest.mark.parametrize('side', [-1, 1])
def test_one_wide_scan_and_persistent_shift(side):
    history = deque(maxlen=11)
    b = Box(9, 1, 13., 3.8*side, 1.15, .95, 6., 0.)
    for i in range(8):
        scan(history, i*.05, replace(b, s=b.s+(i-8)*.3))
    # 길이가 짧게 관측된 감속 차량. 한 장만 중심과 폭이 바뀌면 보류한다.
    jump = replace(b, d=3.25*side, half_length=1.8, half_width=1.25, vd=-side*1.2)
    ob, stable = scan(history, .4, jump)
    assert urgent([ob], 0., 0., 10., None) == [ob]
    assert not urgent([ob], 0., 0., 10., None, stable=stable)
    # 같은 장 재사용은 추가 증거가 아니다. 다음 관측도 실제로 가까워지면 제동한다.
    assert scan(history, .4, jump, age=.1)[1] == stable
    ob, stable = scan(history, .45, replace(jump, d=3.19*side))
    assert urgent([ob], 0., 0., 10., None, stable=stable) == [ob]


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh', [30., 50.])
@pytest.mark.parametrize('lateral', [.3, .7, 1.2, 1.7])
def test_cut_in_is_not_delayed_by_history(side, kmh, lateral):
    p = Planner(straight(length=250), kmh)
    speed = kmh/3.6
    # 0.5초 평행 뒤 합류한다. 종방향으로는 자차가 2m/s씩 가까워진다.
    for i in range(100):
        t = i*.05
        dt = max(0., t-.5)
        y = 3.55-lateral*dt
        vy = lateral if dt else 0.
        car = obstacle(12.-2*t, side*y, vx=speed-2., vy=-side*vy)
        plan = step(p, t, x=5.+t*speed, speed=speed, objects=[car])
        # 두 차의 종방향 점유도 겹치는 첫 예측 틱. 아직 통로 밖이다.
        if y-vy <= 2.15:
            assert y > 2.15 and plan.emergency and plan.speed == 0.
            assert p.hazard_objects[0].track == 1
            break
        assert not plan.emergency
    else:
        pytest.fail('통로 진입 없음')


def test_unreliable_history_does_not_suppress_prediction():
    b = Box(3, 1, 12., -3.4, 1.8, .95, 5., 1.5)
    history = deque(maxlen=11)
    for i in range(7):
        scan(history, .05*i, b)
    assert stationary_edges(history, [b, b], .35, .4) == set()
    assert scan(history, .6, b)[1] == set()
    assert scan(history, .65, replace(b, vs=-4.))[1] == set()


@pytest.mark.parametrize('side', [-1, 1])
def test_overtaking_side_face_then_cut_in(side):
    p = Planner(straight(), 50.)
    # 관측 중심이 7cm 안쪽으로 튀지만 반폭도 9cm 줄어 안쪽 면은 멀어진다.
    samples = [(3.54, .89)]*7 + [(3.50, .82), (3.47, .80), (3.395, .80)]
    for i, (center, width) in enumerate(samples):
        t = .05*i
        car = obstacle(-.35+3.7*(t-.4), side*center, vx=12.4, vy=-side*1.5 if i >= 8 else 0.)
        car.size_m.x, car.size_m.y = 3.46, 2*width
        plan = step(p, t, x=10.+8.7*t, speed=8.7, objects=[car])
        if i == 8:
            assert p.stable_edges == {1}
        # 다음 한 장에서 중심과 면이 함께 이동하면 즉시 제동한다.
        assert plan.emergency == (i == 9)


@pytest.mark.parametrize('side', [-1, 1])
def test_overtake_reused_scan_and_limits(side):
    history = deque(maxlen=11)
    b = Box(1, 1, -.35, side*3.349, 1.734, .838, 12.41, -side*1.505)
    for i in range(8):
        scan(history, .05*i, replace(b, d=side*3.54, half_width=.89, vd=0.))
    # 같은 스캔을 곡선에서 다시 투영하면 옆 속도와 투영 폭이 달라진다.
    first = replace(b, d=side*3.412, half_width=.796, vd=-side*1.188)
    stationary_edges(history, [first], .4, .45, 0., 0.)

    def risk(box, ego_d=0.):
        stable = stationary_edges(history, [box], .4, .5, 0., ego_d)
        return urgent([box], 0., ego_d, 8.73, None, stable=stable)

    assert urgent([b], 0., 0., 8.73, None) == [b]
    assert not risk(b) and len(history) == 9
    # 자차가 옆으로 치우쳐 진입이 임박하거나 이미 겹치면 제동한다.
    assert risk(b, side*.55) == [b]
    assert risk(b, side*1.4) == [b]
    ahead = replace(b, s=5., vs=7.)
    assert risk(ahead) == [ahead]


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh', [30., 50.])
@pytest.mark.parametrize('lateral', [.3, .7, 1.2, 1.7])
def test_cut_in_while_alongside(side, kmh, lateral):
    p = Planner(straight(), kmh)
    speed = kmh/3.6
    # 나란히 달리다가 통로까지 0.8초 남은 거리에서 옆으로 움직이기 시작한다.
    for i in range(10):
        vy = lateral if i == 9 else 0.
        y = 2.15+.8*lateral-.05*vy
        car = obstacle(0., side*y, vx=speed, vy=-side*vy)
        plan = step(p, i*.05, x=10.+i*.05*speed, speed=speed, objects=[car])
        assert plan.emergency == (i == 9)
    assert plan.speed == 0. and p.hazard_objects[0].track == 1
