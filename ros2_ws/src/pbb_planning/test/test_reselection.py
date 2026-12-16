"""선택 뒤 막힌 갓길 경로: 진입 전 정지 상태에서 새 관측으로만 재선택."""
import pytest

from pbb_planning.maneuver import Shift
from pbb_planning.planner import Planner,Pose
from pbb_planning.traffic import boxes,clear
from samples import obstacle,perception,step,straight


def waiting():
    p=Planner(straight(length=200),30)
    p.shift=Shift(20.,34.,2.65)
    p.goal=36.
    p.track=100
    return p


def obstacles(blocked=True):
    result=[obstacle(75.,vx=-4.,track=100)]
    if blocked:result.append(obstacle(18.,-2.9,track=50))
    return result


def test_blocked_plan_reselects_after_stationary_confirmation():
    p=waiting();old=p.shift
    for i in range(6):
        plan=step(p,i*.05,x=5.,speed=0.,objects=obstacles())
        assert plan.reason=='SHOULDER_BLOCKED' and plan.speed==0 and p.shift==old
    plan=step(p,.3,x=5.,speed=0.,objects=obstacles())
    assert plan.reason=='ONCOMING_AVOID' and plan.speed>0 and p.shift!=old
    assert p.shift.start>old.start and p.goal>36.
    objects_now=boxes(p.perception.obstacles,p.history,p.route,p.s,.3)
    assert clear(objects_now,p.shift,p.s,p.goal)


def test_single_scan_cannot_confirm_reselection():
    p=waiting();old=p.shift
    msg=perception(0.,objects=obstacles())
    for i in range(8):
        t=i*.05
        p.on_pose(Pose(t,5.,0.,0.,0.));p.on_perception(msg)
        assert p.step(t).reason=='SHOULDER_BLOCKED'
        assert p.shift==old
    # 새 관측이 충분히 들어온 다음에만 진행한다.
    for t in (.4,.45):
        assert step(p,t,x=5.,speed=0.,objects=obstacles()).reason=='SHOULDER_BLOCKED'
    assert step(p,.5,x=5.,speed=0.,objects=obstacles()).reason=='ONCOMING_AVOID'


def test_one_clear_scan_does_not_resume_old_blocked_path():
    p=waiting();old=p.shift
    assert step(p,0.,x=5.,speed=0.,objects=obstacles()).speed==0
    for i in range(1,6):
        plan=step(p,i*.05,x=5.,speed=0.,objects=obstacles(blocked=i!=2))
        assert plan.reason=='SHOULDER_BLOCKED' and p.shift==old
    plan=step(p,.3,x=5.,speed=0.,objects=obstacles())
    assert plan.reason=='ONCOMING_AVOID' and p.shift!=old


@pytest.mark.parametrize('moving,lateral',[(1.,0.),(0.,-.5)])
def test_motion_or_lateral_departure_prevents_reselection(moving,lateral):
    p=waiting();old=p.shift
    for i in range(12):
        step(p,i*.05,x=5.,y=lateral,speed=moving,objects=obstacles())
        assert p.shift==old and p.goal==36.


def test_mid_shift_and_return_paths_are_not_reselected():
    p=waiting();old=p.shift
    # 예정 진입점을 지난 것만으로 횡이동했다고 간주하지 않는다.
    # 이 반례는 실제 횡위치가 차로 중앙에서 벗어난 상태를 검사한다.
    for i in range(12):
        step(p,i*.05,x=23.,y=-.5,speed=0.,objects=[obstacle(9.,-2.9)])
        assert p.shift==old and p.goal==36.
    p=waiting();p.returning=True;p.shift=Shift(20.,34.,2.65,back=35.2);old=p.shift
    for i in range(12):
        step(p,i*.05,x=35.2,y=-2.65,speed=0.,objects=[obstacle(9.,-2.9)])
        assert p.shift==old and p.goal==36.


def test_no_clear_alternative_keeps_stop():
    p=waiting();old=p.shift
    parked=[obstacle(x,-2.9,track=200+x) for x in range(15,101,5)]
    for i in range(12):
        plan=step(p,i*.05,x=5.,speed=0.,objects=obstacles(False)+parked)
        assert plan.speed==0 and p.shift==old and p.goal==36.


def test_candidate_block_and_input_dropout_restart_confirmation():
    p=waiting();old=p.shift
    step(p,0.,x=5.,speed=0.,objects=obstacles())
    candidate,goal=p.replacement
    changed=obstacles()+[obstacle(goal-5.,-2.65,track=200)]
    for t in (.1,.15,.2,.25,.3,.35):
        step(p,t,x=5.,speed=0.,objects=changed)
        assert p.shift==old
    assert p.step(.9).reason=='ODOMETRY_STALE'
    for t in (1.,1.05,1.1,1.15,1.2,1.25):
        plan=step(p,t,x=5.,speed=0.,objects=obstacles())
        assert plan.speed==0 and p.shift==old
    assert step(p,1.3,x=5.,speed=0.,objects=obstacles()).reason=='ONCOMING_AVOID'


def test_backward_obstacle_stamps_do_not_count_as_new_observations():
    from samples import header
    p=waiting();old=p.shift
    for now,observed in [(0.,0.),(.05,.05),(.1,.1),(.15,.05),(.2,.1),(.25,.05),(.3,.1)]:
        msg=perception(now,objects=obstacles())
        msg.obstacles.header=header(observed)
        p.on_pose(Pose(now,5.,0.,0.,0.));p.on_perception(msg)
        assert p.step(now).reason=='SHOULDER_BLOCKED' and p.shift==old
    assert step(p,.35,x=5.,speed=0.,objects=obstacles()).reason=='ONCOMING_AVOID'


def test_old_scan_cannot_replace_candidate_and_lower_confirmation_clock():
    from samples import header
    p=waiting();old=p.shift
    for t in (0.,.05,.1):step(p,t,x=5.,speed=0.,objects=obstacles())
    proposal=p.replacement
    candidate,goal=proposal
    # 역행 관측이 후보를 막는 내용이어도 후보·확인 기준을 새로 만들지 않는다.
    for now,observed in ((.15,.05),(.2,.1),(.25,.05),(.3,.1)):
        msg=perception(now,objects=obstacles()+[obstacle(goal-5.,-2.65,track=200)])
        msg.obstacles.header=header(observed)
        p.on_pose(Pose(now,5.,0.,0.,0.));p.on_perception(msg)
        assert p.step(now).reason=='SHOULDER_BLOCKED' and p.shift==old
        assert p.replacement==proposal and p.reselection_scan==.1
    assert step(p,.35,x=5.,speed=0.,objects=obstacles()).reason=='ONCOMING_AVOID'
