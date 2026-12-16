"""점군이 붙었다 떨어지거나 관측 면이 바뀌는 경우."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, clusters, rotation, split_tall


def block(x, y, length, width, height):
    a,b,z = np.mgrid[-.5:.51:17j, -.5:.51:13j, .3:height:10j]
    return np.column_stack([x+a.ravel()*length, y+b.ravel()*width, z.ravel()]).astype('f')


@pytest.mark.parametrize('yaw',[0., .6, -1.1])
def test_pillar_and_overhang(yaw):
    car = block(12., -3., 4., 1.8, 1.5)
    pole = block(12., -4.45, .15, .2, 2.85)
    top = block(13., -4.45, 2., .2, 2.86)
    top[:,2] = 2.8
    group = np.vstack([car,pole,top])
    group[:,:2] = group[:,:2] @ rotation(yaw)
    parts = split_tall(group)
    assert sum(map(len,parts))==len(group)
    cars = [o for o in clusters(group) if o['classification']=='VEHICLE']
    assert len(cars)==1
    assert np.allclose(cars[0]['size_m'][:2],[4.,1.8],atol=.08)
    assert cars[0]['size_m'][2]<1.6


def test_tall_van_stays_whole():
    van = block(13.,3.,5.5,1.9,2.7)
    assert len(split_tall(van))==1
    obj, = clusters(van)
    assert obj['classification']=='VEHICLE' and obj['size_m'][2]>2.5


@pytest.mark.parametrize('speed',[0.,-3.])
def test_pillar_does_not_take_vehicle_track(speed):
    tracker = Tracker()
    for i in range(12):
        t = i*.05
        x = 18.+speed*t
        fragment = 5<=i<=7
        points = block(x, -1.1, .48, .1, 2.5) if fragment else block(x,0.,4.,2.,1.5)
        objects = tracker.detect(points,t,[0.,0.,0.,0.])
        obj, = [o for o in objects if tracker.tracks[o['track_id']][0][-1][0]==t]
        if i==0:
            vehicle = obj['track_id']
        if fragment:
            assert obj['classification']=='UNKNOWN'
            assert obj['track_id']!=vehicle
        else:
            assert obj['track_id']==vehicle
            if i>=2:
                assert obj['velocity_valid']
                assert np.allclose(obj['velocity_mps'][:2],[speed,0.],atol=.001)


def test_stationary_van_with_changing_far_side():
    tracker = Tracker()
    for i in range(30):
        wide = i%8<6
        width = 2.85 if wide else 1.85
        points = block(8., -1.9-width/2, 5.6, width, 3.3 if wide else 2.5)
        obj, = tracker.detect(points,i*.05,[0.,0.,0.,0.])
        assert obj['classification']=='VEHICLE'
        if i==0:
            vehicle = obj['track_id']
        assert obj['track_id']==vehicle
        if i==5:
            assert obj['velocity_valid']
        assert not obj['velocity_valid'] or abs(obj['velocity_mps'][1])<.1


def test_shortening_side_keeps_front_speed():
    tracker = Tracker()
    for i in range(10):
        t = i*.05
        length = 4.5-3*t
        x = 25.-4*t
        pts = block(x+length/2,0.,length,1.8,1.5)
        obj, = tracker.detect(pts,t,[0.,0.,0.,0.])
        if i>=4:
            assert obj['velocity_valid']
            assert np.allclose(obj['velocity_mps'][:2],[-4.,0.],atol=.05)


def test_self_mask_cuts_off_vehicle_face():
    tracker = Tracker()
    for i in range(8):
        pts = block(3.8-.02*i,0.,2.6-.04*i,1.7,1.5)
        pts[pts[:,0]<2.501,0] = 2.501
        obj, = tracker.detect(pts,i*.05,[0.,0.,0.,0.])
        assert not obj['velocity_valid']


@pytest.mark.parametrize('heights,step,expected',[
    ([.35,.85,1.1],.05,True), ([.9,.9,.9],.05,False), ([.35,.85,1.1],.15,False)])
def test_sparse_points_need_vertical_extent_and_continuity(heights,step,expected):
    tracker = Tracker()
    for i,z in enumerate(heights):
        cloud = np.array([[24.-.4*i,-2.+.06*i,z]],dtype='f')
        objects = tracker.detect(cloud,step*i,[.4*i,0.,0.,0.])
        if i<2 or not expected:
            assert not objects
        else:
            obj, = objects
            assert obj['classification']=='PEDESTRIAN'
            assert not obj['velocity_valid']


def test_vehicle_keeps_motion_when_both_sides_vary():
    tracker = Tracker()
    for i in range(12):
        # 양 끝면이 모두 달라져도 중심 이동은 매번 같은 방향이다.
        t = .05*i
        cloud = block(26.-6*t, 3., 4.5 if i%2 else 3., 1.8, 1.5)
        obj, = tracker.detect(cloud,t,[0.,0.,0.,0.])
        if i>=3:
            assert obj['velocity_valid']
            assert np.allclose(obj['velocity_mps'][:2],[-6.,0.],atol=.1)


@pytest.mark.parametrize('yaw',[0., .68, -1.2])
def test_two_supports_beside_car(yaw):
    car = block(12.,-3.,4.,1.8,1.5)
    poles = [block(x,-4.45,.15,.2,2.85) for x in (10.4,13.6)]
    roof = block(12.,-4.45,3.2,.2,2.85)
    roof[:,2] = 2.8
    group = np.vstack([car,*poles,roof])
    group[:,:2] = group[:,:2] @ rotation(yaw)
    parts = split_tall(group)
    assert len(parts)==4
    assert np.array_equal(parts[0],group[:len(car)])
    assert sorted(map(tuple,np.vstack(parts)))==sorted(map(tuple,group))
    cars = [o for o in clusters(group) if o['classification']=='VEHICLE']
    assert len(cars)==1
    assert np.allclose(cars[0]['size_m'],[4.,1.8,1.35],atol=.08)


@pytest.mark.parametrize('length,valid',[(2.,False),(4.,True)])
def test_same_center_after_gap_with_changed_size(length,valid):
    tracker = Tracker()
    for t in [0.,.05,.1,.15,.4]:
        cloud = block(16.,2.,length if t==.4 else 4.,1.8,1.5)
        obj, = tracker.detect(cloud,t,[0.,0.,0.,0.])
        if t==0.:
            key = obj['track_id']
    assert obj['track_id']==key
    assert obj['velocity_valid']==valid


@pytest.mark.parametrize('speed,t,expected',[
    (0.,1.5,'UNKNOWN'), (6.,1.5,'PEDESTRIAN'),
    (0.,2.2,'PEDESTRIAN'), (0.,.05,'PEDESTRIAN')])
def test_short_return_after_car(speed,t,expected):
    tracker = Tracker()
    for i in range(4):
        stamp = .05*i
        cloud = block(15.+(speed-5.)*stamp,0.,4.,1.8,1.5)
        tracker.detect(cloud,stamp,[5.*stamp,0.,0.,0.])
    obj, = tracker.detect(block(12.,0.,.5,.3,1.1),t,[3.,0.,0.,0.])
    assert obj['classification']==expected
    assert np.allclose(obj['center'][:2],[12.,0.],atol=.01)


def test_low_person_leaving_parked_car():
    tracker = Tracker()
    for i in range(5):
        tracker.detect(block(15.,0.,4.,1.8,1.5),i*.05,[0.,0.,0.,0.])
    for i in range(3):
        obj, = tracker.detect(block(15.,.75+.08*i,.4,.3,1.1),1.+i*.05,[0.,0.,0.,0.])
        if i==0:
            assert obj['classification']=='UNKNOWN'
    assert obj['velocity_valid'] and obj['classification']=='PEDESTRIAN'
