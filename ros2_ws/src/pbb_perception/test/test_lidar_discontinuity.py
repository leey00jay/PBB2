"""기둥과 덮개의 반사, 관측 크기가 달라지는 추적."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, clusters, motion, rotation, split_tall


def slab(x, y, length, width, height):
    u,v,z = np.mgrid[-.5:.5:13j,-.5:.5:7j,.3:height:7j]
    return np.column_stack([x+u.ravel()*length,y+v.ravel()*width,z.ravel()]).astype('f')


@pytest.mark.parametrize('yaw',[0.,.38,-.7])
@pytest.mark.parametrize('pole',[False,True])
def test_separate_overhead_returns(yaw,pole):
    car = slab(14.,-2.,3.6,1.5,1.45)
    # 기둥 바로 위에는 점이 없고 덮개는 옆으로 비껴 있다.
    roof = np.array([[x,-3.28,2.8] for x in np.arange(10.,12.85,.15)],dtype='f')
    parts = [car,roof]
    if pole:
        parts.append(slab(13.15,-3.38,.1,.1,2.45))
    cloud = np.vstack(parts)
    cloud[:,:2] = cloud[:,:2] @ rotation(yaw)
    separated = split_tall(cloud)
    assert len(separated)==len(parts)
    assert sorted(map(tuple,np.vstack(separated)))==sorted(map(tuple,cloud))
    assert np.array_equal(separated[0],cloud[:len(car)])
    vehicles = [o for o in clusters(cloud) if o['classification']=='VEHICLE']
    assert len(vehicles)==1
    assert np.allclose(vehicles[0]['size_m'],[3.6,1.5,1.3],atol=.02)


def test_roof_on_same_footprint_stays_attached():
    car = slab(11.,2.,4.,1.8,1.5)
    roof = car[::7].copy()
    roof[:,2] = 2.65
    assert len(split_tall(np.vstack([car,roof])))==1


@pytest.mark.parametrize('before,now',[
    ((1.2,.2,1.1),(2.8,1.6,1.2)),
    ((3.1,1.7,1.4),(1.3,.3,1.4)),
    ((2.9,.3,1.3),(3.,1.8,1.3)),
])
def test_size_jump_beats_fast_center_fit(before,now):
    v = np.array([4.,0.])
    history = [(t,np.array([18.,0.])+v*t) for t in (0.,.05,.1,.15)]
    obj = dict(classification='VEHICLE',center=[18.6,0.,.7],size_m=now,yaw=0.)
    valid,_ = motion(history,[before]*3+[now],[None]*4,obj,v)
    assert not valid


def test_changing_identity_is_not_pedestrian_motion():
    v = np.array([0.,2.])
    history = [(t,np.array([16.,.5])+v*t) for t in (0.,.05,.1)]
    size = (.6,.25,1.35)
    obj = dict(classification='PEDESTRIAN',center=[16.,.7,.8],size_m=size,yaw=0.)
    for prior,shapes in [('CYCLIST',[(.3,.2,2.5),(1.2,.8,1.35),size]),
                         ('VEHICLE',[size]*3)]:
        valid,_ = motion(history,shapes,[None]*3,obj,v,prior)
        assert not valid
    assert motion(history,[size]*3,[None]*3,obj,v,'UNKNOWN')[0]


def test_sparse_fragment_keeps_occupancy_then_recovers_crossing():
    tracker = Tracker()
    for i in range(12):
        y = .08*i
        if i<3:
            cloud = slab(16.,y,3.,1.5,1.35)
        else:
            cloud = np.array([[16.+x,y,z] for x,z in [(-.2,.3),(0.,.8),(.2,1.35)]])
        obj, = tracker.detect(cloud,.05*i,[0.,0.,0.,0.])
        if i==0:
            key = obj['track_id']
        assert obj['track_id']==key
        assert np.allclose(obj['center'][:2],[16.,y],atol=.01)
        if i==3:
            assert obj['classification']=='UNKNOWN' and not obj['velocity_valid']
    assert obj['classification']=='PEDESTRIAN' and obj['velocity_valid']
    assert np.allclose(obj['velocity_mps'][:2],[0.,1.6],atol=.01)


def test_disconnected_top_needs_support_above_person_height():
    car = slab(14.,-2.,3.6,1.5,1.45)
    short = slab(13.15,-3.38,.1,.1,2.07)
    roof = np.array([[x,-3.28,2.8] for x in np.arange(10.,12.85,.15)],dtype='f')
    cloud = np.vstack([car,short,roof])
    # 사람처럼 보이는 짧은 반사를 덮개 지지대로 가정해 분리하지 않는다.
    assert len(split_tall(cloud))==1
