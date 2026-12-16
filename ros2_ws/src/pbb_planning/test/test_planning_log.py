"""판단에 실제로 쓰인 위험 물체만 그 틱의 기록에 남긴다."""
import json

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Planner
from pbb_planning.planning_log import plan_line
from samples import obstacle, step, straight


def record(p, plan):
    return json.loads(plan_line(p, plan, p.last_time, 10, p.perception.sequence_id))


def test_direct_hits_exclude_safe_objects_and_brake_hold():
    p = Planner(straight(), 30)
    assert record(p, step(p))['hazard_objects'] == []
    a = step(p, .05, objects=[obstacle(8.1236, -.4567, 1.2344, .9876, track=13),
                              obstacle(7., 4., track=99), obstacle(2., kind=0, track=42)])
    r = record(p, a)
    assert r['emergency_stop'] and not r['horn']
    assert r['hazard_objects'] == [
        dict(track_id=13, classification='VEHICLE', gap=3.374, d=.457, vs=1.234,
             vd=-.988, half_length=2.25, half_width=.95),
        dict(track_id=42, classification='UNKNOWN', gap=-.8, d=0., vs=0.,
             vd=0., half_length=.3, half_width=.3)]
    hold = record(p, step(p, .1))
    assert hold['emergency_stop'] and hold['hazard_objects'] == []


def test_predicted_pedestrian_then_missing_input():
    p = Planner(straight(), 30)
    person = obstacle(19., -2.5, vy=1.8, kind=2, track=71)
    r = record(p, step(p, objects=[person]))
    assert r['emergency_stop'] and r['horn']
    assert r['hazard_objects'] == [
        dict(track_id=71, classification='PEDESTRIAN', gap=16.2, d=2.5, vs=0.,
             vd=-1.8, half_length=.3, half_width=.3)]
    stale = record(p, p.step(.5))
    assert stale['reason'] == 'ODOMETRY_STALE' and stale['hazard_objects'] == []


def test_reselected_path_logs_final_check_only():
    p = Planner(straight(length=200), 30)
    p.shift, p.goal, p.track = Shift(20., 34., 2.65), 36., 100
    objects = [obstacle(2.5, -2.9, track=50), obstacle(75., vx=-4., track=100)]
    for t in (0., .1, .2, .3):
        r = record(p, step(p, t, x=19.9, speed=0., objects=objects))
        assert r['emergency_stop']
        assert [b['track_id'] for b in r['hazard_objects']] == ([50] if t < .3 else [])
