"""지도와 판단 함수만으로 고속 주행 및 실제 옆 차 오인 조건을 검사한다."""
from collections import deque
from dataclasses import replace
import json
from pathlib import Path

import pytest

from high_speed_model import DT, Drive, oncoming, parking
from pbb_planning.hdmap import load_route
from pbb_planning.planner import Mode, Planner
from pbb_planning.route import Signal
from pbb_planning.traffic import Box, stationary_edges, urgent
from samples import obstacle, step, straight


@pytest.fixture(scope='module')
def town():
    config = Path(__file__).resolve().parents[4]/'config'
    settings = json.loads((config/'planning.json').read_text())
    assert settings['normal_speed_kmh'] == 50
    return load_route(config, settings['xodr'])


def test_ice_settled_before_bend_and_no_acceleration(town):
    assert town.speed(120., 50/3.6, 50.) == 50/3.6
    assert 30/3.6 < town.speed(150., 50/3.6, 50.) < 50/3.6
    for i in range(1750, 2681):
        assert town.speed(i/10, 30/3.6, 50.) == pytest.approx(30/3.6)
    assert town.speed(269., 30/3.6, 50.) == 50/3.6
    car = Drive(town, 190., 30.)
    for i in range(25):
        plan = car.plan(i*DT, lane_valid=False)
        assert plan.reason == 'ICE_CAUTION' and plan.mode == Mode.CAUTIOUS
        assert plan.speed == 30/3.6
    assert car.plan(1.25, objects=[car.box(197., 0., kind=2)]).emergency


@pytest.mark.parametrize('kmh,lag', [(30, 4), (35, 4), (40, 2)])
def test_fast_avoid_and_resume(town, kmh, lag):
    trace = []
    gap, back, peak, _, lights, seen, goal, reasons = oncoming(
        town, kmh, start=299.694, lag=lag, trace=trace)
    first = next(i for i, r in enumerate(trace) if r[6] == 'RETURN_LANE')
    assert all(r[6] == 'WAIT_PASS' and r[3] < .05 for r in trace[first-64:first-60])
    assert [r[6] for r in trace[first-60:first]] == ['RETURN_PREP']*20 + ['RETURN_SIGNAL']*40
    assert all(r[3] < .05 and not r[7] for r in trace[first-60:first])
    assert trace[first][3] < .05 and trace[first][5] < -5.
    assert abs(trace[-1][2]) < .4 and abs(trace[-1][4]) < .08727
    assert gap >= .5 and back <= 10. and 2.8 < peak < 3.3
    assert lights and seen < 61. and goal < 348.
    assert reasons == ['FOLLOW', 'ONCOMING_AVOID', 'RETURN_LANE', 'RETURN_PREP',
                       'RETURN_SIGNAL', 'WAIT_PASS']


def test_fast_avoid_needs_empty_shoulder_and_room_before_signal():
    for road in (straight(shoulder=0.), straight(shoulder=2.635)):
        road.signals = [Signal('1', 42., road.point(42.))] if road.road(5.).shoulder else []
        p = Planner(road, 50)
        for i in range(3):
            a = step(p, DT*i, speed=50/3.6, color=3, objects=[obstacle(61.-i, vx=-10.)])
            if i < 2:
                assert not a.hazards
        assert a.reason == 'NO_SPACE' and a.hazards and not a.speed


@pytest.mark.parametrize('kmh,delay,lag', [(45., 1.15, 2), (50., 1.15, 2), (50., 1.5, 4)])
def test_camera_failure_at_speed_and_late_pole(town, kmh, delay, lag):
    s, d, yaw, margin, stop, locks, goals, states = parking(town, kmh, delay, lag)
    assert 695. < s < 748. and d > 2.83 and abs(yaw) < 2.
    assert margin > 0. and stop < 30. and locks == 0
    assert states == ['CAMERA_FAILED_PULL_OVER', 'CAMERA_FAILED_STOP']
    if goals[0] > 750.:
        assert goals[-1] < 748.


@pytest.mark.parametrize('lag', [0, 2, 4])
def test_red_light_at_speed_and_green_release(lag):
    road = straight(length=250)
    road.signals = [Signal('1', 70., road.point(70.))]
    car = Drive(road, 10., 50., lag)
    first = None
    for i in range(320):
        plan = car.plan(i*DT, color=1)
        if plan.reason == 'RED_LIGHT' and first is None:
            first = 70.-car.s
        car.move(plan)
    print('red', lag, first, 70.-car.s, car.lock_ticks)
    assert 49. <= first <= 50. and not car.v and 2.8 < 70.-car.s < 3.7
    assert not car.lock_ticks and plan.reason == 'RED_LIGHT'
    assert car.plan(16., color=3).speed == 50/3.6


@pytest.mark.parametrize('side', [-1, 1])
def test_apparent_entry_vs_actual_cut_in(side):
    history = deque(maxlen=11)
    neighbor = Box(4, 1, 13.436, side*3.746, 2.25, .826, 5.884, 0.)
    for i in range(8):
        t = i*DT
        stationary_edges(history, [replace(neighbor, s=neighbor.s+(t-.4)*5.884)], t, t+.05)
    # w26_1. 관측 시각에서 바깥 면은 그대로이고 폭과 중심만 바뀐다.
    wider = replace(neighbor, d=side*3.299, vd=-side*1.17, half_width=1.278)

    def risk(b, prior):
        stable = stationary_edges(prior.copy(), [b], .4, .45)
        return urgent([b], 0., 0., 30/3.6, None, stable=stable)

    assert risk(wider, deque()) == [wider]
    assert not risk(wider, history)
    # 실제 이동은 폭이 그대로이거나 바깥 면도 함께 움직인다. 첫 위험 틱에 제동한다.
    for real in (replace(wider, half_width=.826, vd=-side*1.5),
                 replace(wider, d=side*3.08), replace(wider, d=side*2.3),
                 replace(wider, kind=2), replace(wider, kind=3), replace(wider, kind=0)):
        assert risk(real, history) == [real]
    assert urgent([wider], 0., 0., 30/3.6, lambda _: 0., stable={4}) == [wider]


def test_ice_steady_when_distant_lead_appears_but_yields_to_slower_vehicle():
    road = straight(length=250)
    road.ice_zone = (5., 120., 30/3.6)
    for lead, gap in [(10., 20.), (4., 14.)]:
        p = Planner(road, 50)
        for i in range(6):
            t = i*DT
            a = step(p, t, x=10.+6.5*t, speed=6.5,
                     objects=[obstacle(gap+4.75+(lead-6.5)*t, vx=lead)])
        if lead > 9.:
            assert a.reason == 'ICE_CAUTION' and a.speed == 30/3.6
        else:
            assert a.reason == 'FOLLOW_CAR' and a.speed < 30/3.6


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh', [30., 50.])
def test_forced_lane_change_on_first_predicted_overlap(side, kmh):
    p = Planner(straight(length=200), kmh)
    for i in range(21):
        t = i*DT
        # 0.4초 이력을 쌓고 같은 폭으로 실제 접근한다. y는 경로 d와 반대 부호다.
        y = 3.75-1.2*max(0., t-.4)
        v = kmh/3.6
        item = obstacle(13.4-2.*t, side*y, vx=v-2., vy=-1.2*side if t > .4 else 0.)
        a = step(p, t, x=5.+v*t, speed=v, objects=[item])
        if y-1.2 <= 1.2+.95:
            assert a.emergency and p.hazard_objects[0].track == 1
            break
        assert not a.emergency
    else:
        pytest.fail('예측 진입 없음')


def test_red_signal_after_avoidance(town):
    trace = []
    _, back, _, _, lights, _, _, _ = oncoming(
        town, 30., ego=45., seen=64., start=299.694, lag=0, trace=trace, red=True)
    _, s, d, v, _, _, reason, _, _ = trace[-1]
    assert lights and back <= 10. and abs(d) < .4
    assert not v and reason == 'RED_LIGHT' and 2.8 < 357.894-s < 3.7


def test_high_speed_shoulder_keeps_clearance_even_before_body_overlap(town):
    # 50km/h 직선에서 관측된 순간 최고 속도로 진입한다.
    s, _, _, margin, stop, _, goals, _ = parking(town, ego=51.3, delay=1.15)
    assert len(goals) == 2 and goals[-1] < 748. < goals[0]
    assert s < 748. and margin > 0. and stop < 30.
