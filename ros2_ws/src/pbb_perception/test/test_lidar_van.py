"""높은 차량의 끝면과 끊긴 옆면, 격자에서 붙는 길가 기둥."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation, split_tall


def panel():
    y,z = np.mgrid[-.9:.9:9j,.35:2.35:5j]
    rear = np.column_stack([np.full(y.size,12.),y.ravel(),z.ravel()])
    side = [[12.3,.9,1.],[12.6,.9,1.7],[12.9,.9,1.4]]
    return np.vstack([rear,side])


def post():
    z = np.linspace(.3,3.6,10)
    return np.column_stack([np.full(len(z),12.5),np.full(len(z),-1.5),z])


@pytest.mark.parametrize('yaw',[0.,.43,1.2])
def test_post_beside_tall_vehicle(yaw):
    body,pole = panel(),post()
    group = np.vstack([body,pole])
    group[:,:2] = group[:,:2] @ rotation(yaw)
    a,b = split_tall(group)
    assert np.array_equal(a,group[:len(body)])
    assert np.array_equal(b,group[len(body):])
    # 지붕 바로 위 높은 점만으로는 지지대가 아니다.
    assert len(split_tall(np.vstack([body,pole[pole[:,2]>2.6]])))==1


@pytest.mark.parametrize('sign',[-1,1])
def test_van_id_and_speed_with_intermittent_post(sign):
    tracker = Tracker()
    side = [[16.,.91,.65],[16.2,.76,1.2],[16.4,1.06,1.5],[16.6,.92,1.9]]
    person = [[19.6,.95,.4],[19.8,.95,1.],[20.,.95,1.7]]
    for i in range(10):
        t = .05*i
        rear = panel() if i%3 else panel()[:-2]
        cloud = np.vstack([rear,post() if i%2 else np.empty((0,3)),side,person])
        cloud[:,0] -= 4*t
        cloud[:,1] = sign*(cloud[:,1]-2.9)
        objects = tracker.detect(cloud,t,[4*t,0.,0.,0.])
        van, = [o for o in objects if o['classification']=='VEHICLE']
        if i==0:
            key = van['track_id']
        assert van['track_id']==key
        assert np.allclose(van['center'][:2],[14.8-4*t,-2.9*sign],atol=.01)
        if i>=2:
            # float32 좌표 2개의 차를 0.1초로 나눈 첫 유효 속도의 반올림 오차.
            rounding = 2*np.spacing(np.float32(14.8))/.1 if i==2 else 0.
            assert van['velocity_valid'] and np.allclose(van['velocity_mps'],0.,atol=rounding)
        ped, = [o for o in objects if o['classification']=='PEDESTRIAN']
        assert abs(ped['center'][0]+4*t-19.8)<.01


def test_edge_jitter_is_not_inward_motion():
    class Road:
        def keep(self,xy):
            return xy[:,1]<=3.

    tracker = Tracker(Road())
    for i,y in enumerate([2.96,2.83,2.85]):
        cloud = np.array([[12.,y,.35],[12.08,y,1.05]])
        o, = tracker.detect(cloud,.05*i,[0.,0.,0.,0.])
    assert o['velocity_valid'] and o['velocity_mps'][1]<-.5
    assert o['classification']=='UNKNOWN'


def test_vehicle_history_does_not_supply_person_velocity():
    tracker = Tracker()
    sedan = panel()[:-3]
    sedan[:,2] *= .65
    car, = tracker.detect(sedan,0.,[0.,0.,0.,0.])
    for t,dy in [(.2,0.),(.35,.08),(.4,.15)]:
        height = 1.1 if t<.4 else 1.65
        cloud = np.array([[14.,dy,.4],[14.2,dy,.8],[14.4,dy,height]])
        obj, = tracker.detect(cloud,t,[0.,0.,0.,0.])
        assert obj['track_id']==car['track_id']
        if t==.35:
            assert obj['classification']=='UNKNOWN'
            assert not obj['velocity_valid']
    assert obj['classification']=='PEDESTRIAN'
    assert obj['velocity_valid']
