"""원거리 한 줄 반사, 흔들리는 상자 중심, 두 조각으로 보이는 차량."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, clusters, rotation


def stripe(x, y=0., height=.45):
    return np.array([[x,y+dy,height] for dy in [-.55,0.,.55]],dtype='f')


@pytest.mark.parametrize('speed',[0.,-4.])
def test_low_distant_face_needs_repeated_motion(speed):
    tracker = Tracker()
    for i in range(7):
        t = .05*i
        pose = [6*t,0.,0.,0.]
        obj, = tracker.detect(stripe(61.+(speed-6)*t),t,pose)
        assert obj['classification']=='VEHICLE'
        assert obj['velocity_valid']==(i>=2)
        if i>=2:
            assert np.allclose(obj['velocity_mps'][:2],[speed,0.],atol=.01)


def test_low_returns_need_vehicle_geometry():
    # 근거리 낮은 반사나 두 점, 비스듬한 선, 높이가 뒤섞인 점은 제외한다.
    oblique = stripe(60.)
    oblique[:,0] += oblique[:,1]
    uneven = stripe(60.)
    uneven[1,2] += .15
    for cloud in [stripe(15.),stripe(60.)[:2],oblique,uneven,stripe(60.,height=.26)]:
        assert clusters(cloud)==[]


def test_scattered_centers_do_not_establish_motion():
    tracker = Tracker()
    # 같은 크기의 상자로 복원돼도 관측 중심이 양쪽으로 번갈아 튄다.
    for i,y in enumerate([0.,.45,-.1,.4,-.2]):
        obj, = tracker.detect(stripe(52.,y),.05*i,[0.,0.,0.,0.])
        if i==0:
            first = obj['track_id']
        assert obj['track_id']==first
        assert abs(obj['center'][1]-y)<.001
        if i<4:
            assert not obj['velocity_valid']
        else:
            assert obj['velocity_valid'] and np.allclose(obj['velocity_mps'],0.)


@pytest.mark.parametrize('sign',[-1,1])
def test_dense_corner_and_separate_side_use_observed_orientation(sign):
    x,y = np.mgrid[-.6:.6:7j,-.8:.8:9j]
    main = np.column_stack([x.ravel(),y.ravel(),np.linspace(.3,1.45,x.size)])
    side = np.array([[1.65,.8,.3],[1.73,.8,.65],[1.8,.8,1.05]])
    cloud = np.vstack([main,side])
    cloud[:,1] *= sign
    yaw = .21*sign
    cloud[:,:2] = cloud[:,:2] @ rotation(yaw).T + [16.,0.]
    car, = clusters(cloud)
    assert car['classification']=='VEHICLE'
    assert abs(np.sin(car['yaw']-yaw))<.03
    assert np.allclose(car['size_m'][:2],[2.4,1.6],atol=.03)


def test_sparse_face_can_move_across_view():
    tracker = Tracker()
    for i in range(8):
        t = .05*i
        car, = tracker.detect(stripe(50.,1.5*t),t,[0.,0.,0.,0.])
        if i>=2:
            assert car['velocity_valid']
            assert np.allclose(car['velocity_mps'][:2],[0.,1.5],atol=.01)
