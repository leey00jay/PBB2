"""실제 차로 중앙에 정지한 차의 미래 회피경로 복구와 위험 차단."""
import pytest
from pbb_planning.maneuver import Shift
from pbb_planning.planner import Pose
from pbb_planning.traffic import boxes, clear, urgent
from samples import obstacle,perception,step,straight,header

from pbb_planning import planner as module
Planner=module.Planner

def waiting():
 p=Planner(straight(length=200),30);p.shift=Shift(20.,34.,2.65);p.goal=36.;p.track=100
 return p

def objects(extra=()):
 return [obstacle(2.5,-2.9,track=50),obstacle(75.,vx=-4.,track=100),*extra]

def test_expired_entry_schedule_recovers_only_after_confirmation_and_brake_hold():
 p=waiting();old=p.shift
 for t in (0.,.1,.2):
  plan=step(p,t,x=19.9,speed=0.,objects=objects());assert plan.emergency and p.shift==old
 plan=step(p,.3,x=19.9,speed=0.,objects=objects());assert plan.emergency and p.shift!=old
 arr=boxes(p.perception.obstacles,p.history,p.route,p.s,.3)
 assert clear(arr,p.shift,p.s,p.goal) and not urgent(arr,p.s,p.d,p.brake_speed,p.shift)
 for i in range(4,18):assert step(p,i*.1,x=19.9,speed=0.,objects=objects()).emergency
 plan=step(p,1.8,x=19.9,speed=0.,objects=objects());assert not plan.emergency and plan.speed>0

@pytest.mark.parametrize('extra',[obstacle(4.,track=60),obstacle(3.,kind=2,track=60),obstacle(4.,vx=-4.,track=60)])
def test_current_lane_vehicle_pedestrian_oncoming_keep_maximum_brake(extra):
 p=waiting();old=p.shift
 for i in range(15):
  plan=step(p,i*.1,x=19.9,speed=0.,objects=objects([extra]))
  assert plan.emergency and p.shift==old and not p.reselecting
  if extra.classification==2:assert plan.horn

@pytest.mark.parametrize('y,yaw,speed,returning',[(-.5,0.,0.,False),(0.,.2,0.,False),(0.,0.,1.,False),(0.,0.,0.,True)])
def test_actual_departure_heading_motion_or_return_prohibit_replacement(y,yaw,speed,returning):
 p=waiting();old=p.shift;p.returning=returning
 if returning:p.shift=Shift(20.,34.,2.65,back=35.2);old=p.shift
 for i in range(15):
  t=i*.1;p.on_pose(Pose(t,19.9,y,yaw,speed));p.on_perception(perception(t,objects=objects()));p.step(t)
  assert p.shift==old and not p.reselecting

def test_departure_latches_even_after_return_to_lane_center():
 p=waiting();old=p.shift
 step(p,0.,x=19.9,y=-.5,speed=0.,objects=objects())
 for i in range(1,15):step(p,i*.1,x=19.9,speed=0.,objects=objects());assert p.shift==old
 assert p.shift_departed

def test_occupied_current_body_or_no_alternative_keeps_stop():
 for extra in [[obstacle(-4.,track=60)], [obstacle(x,-2.9,track=200+x) for x in range(5,101,5)]]:
  p=waiting();old=p.shift
  for i in range(15):
   plan=step(p,i*.1,x=19.9,speed=0.,objects=objects(extra));assert plan.speed==0 and p.shift==old

def test_duplicate_and_backward_scans_do_not_fill_recovery_confirmation():
 p=waiting();old=p.shift
 for now,stamp in [(0.,0.),(.1,.1),(.2,.1),(.3,0.),(.4,.1)]:
  msg=perception(now,objects=objects());msg.obstacles.header=header(stamp)
  p.on_pose(Pose(now,19.9,0.,0.,0.));p.on_perception(msg);assert p.step(now).emergency and p.shift==old
 assert p.replacement_samples==2
 for t in (.45,.5):step(p,t,x=19.9,speed=0.,objects=objects())
 assert p.shift!=old

def test_danger_interrupts_candidate_then_requires_fresh_confirmation():
 p=waiting();old=p.shift
 for t in (0.,.1,.2):step(p,t,x=19.9,speed=0.,objects=objects())
 assert p.replacement_samples==3
 assert step(p,.3,x=19.9,speed=0.,objects=objects([obstacle(3.,kind=2,track=60)])).horn
 assert p.replacement is None
 for t in (.4,.5,.6):assert step(p,t,x=19.9,speed=0.,objects=objects()).emergency and p.shift==old
 assert step(p,.7,x=19.9,speed=0.,objects=objects()).emergency and p.shift!=old

@pytest.mark.parametrize('kind',[2,3])
def test_future_candidate_crossing_hazard_blocks_confirmation(monkeypatch,kind):
 p=waiting();old=p.shift
 candidate=Shift(20.,34.,2.65,back=35.2)
 moving=obstacle(4.1,-3.2,vx=-2.,vy=1.,kind=kind,track=60)
 monkeypatch.setattr(module,'find_space',lambda *args:(candidate,36.))
 for i in range(15):
  t=i*.1;plan=step(p,t,x=19.9,speed=0.,objects=[moving])
  arr=boxes(p.perception.obstacles,p.history,p.route,p.s,t)
  assert not urgent(arr,p.s,p.d,0.,None)
  assert clear(arr,candidate,p.s,candidate.back+candidate.back_length)
  assert urgent(arr,p.s,p.d,0.,candidate)
  assert not p.replacement_clear(arr,candidate)
  assert plan.emergency and plan.horn and p.shift==old and p.replacement is None
