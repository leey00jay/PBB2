"""첫 역주행 인정과 인정 뒤의 기존 추적을 분리해 검사한다."""
import pytest

from pbb_planning.planner import Planner, Pose
from samples import obstacle, step, straight


def incoming(track=1, gap=60., t=0.):
    item = obstacle(gap-9.*t, vx=-9., track=track)
    item.size_m.z = .18
    return item


def test_single_tick_has_no_yield_or_hold():
    p = Planner(straight(), 30)
    assert step(p, objects=[incoming()]).reason == 'FOLLOW'
    for i in range(1, 15):
        assert step(p, i*.05).reason == 'FOLLOW'
    assert p.oncoming_since is None and p.track is None


def test_three_ticks_yield_then_hold_on_loss():
    p = Planner(straight(), 30)
    for i in range(3):
        a = step(p, i*.05, objects=[incoming(t=i*.05)])
        assert a.reason == ('ONCOMING_YIELD' if i == 2 else 'FOLLOW')
    assert p.track == 1 and p.oncoming_since == pytest.approx(.1)
    assert step(p, .7).reason == 'ONCOMING_YIELD'
    assert step(p, .75).reason == 'FOLLOW'


@pytest.mark.parametrize('middle', [[], [incoming(2)], [obstacle(60., valid=False)]])
def test_interruption_or_new_id_restarts_counter(middle):
    p = Planner(straight(), 30)
    for i, objects in enumerate([[incoming()], [incoming(t=.05)], middle,
                                 [incoming(t=.15)], [incoming(t=.2)]]):
        assert step(p, .05*i, objects=objects).reason == 'FOLLOW'
    assert step(p, .25, objects=[incoming(t=.25)]).reason == 'ONCOMING_AVOID'
    assert p.track == 1


def test_same_scan_alone_cannot_start_but_two_scans_in_three_ticks_can():
    p = Planner(straight(), 30)
    assert step(p, objects=[incoming()]).reason == 'FOLLOW'
    for t in (.05, .1):
        p.on_pose(Pose(t, 5., 0., 0., 8.))
        assert p.step(t).reason == 'FOLLOW'
    assert step(p, .15, objects=[incoming(t=.15)]).reason == 'ONCOMING_YIELD'


def test_count_each_track_once_and_only_select_confirmed_vehicle():
    p = Planner(straight(), 30)
    assert step(p, objects=[incoming()]*3).reason == 'FOLLOW'
    assert step(p, .05, objects=[incoming(t=.05), incoming(2, 32.)]).reason == 'FOLLOW'
    assert step(p, .1, objects=[incoming(2, 31.), incoming(t=.1)]).reason == 'ONCOMING_YIELD'
    assert p.track == 1


def test_skipped_tick_and_invalid_lidar_break_confirmation():
    p = Planner(straight(), 30)
    for t in (0., .05, .15, .2):
        assert step(p, t, objects=[incoming(t=t)]).reason == 'FOLLOW'
    assert step(p, .25, lidar=3, objects=[incoming()]).reason == 'LIDAR_UNAVAILABLE'
    for t in (.3, .35):
        assert step(p, t, objects=[incoming(t=t)]).reason == 'FOLLOW'
    assert step(p, .4, objects=[incoming(t=.4)]).reason == 'ONCOMING_AVOID'


def test_immediate_danger_still_brakes_on_first_tick():
    p = Planner(straight(), 30)
    a = step(p, objects=[incoming(gap=7.)])
    assert a.emergency and a.reason == 'OBSTACLE_BRAKE' and p.oncoming_since is None
