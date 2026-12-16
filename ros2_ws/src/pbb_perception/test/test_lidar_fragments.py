"""큰 차 옆면이 끊기거나 지도 경계에 걸린 작은 점군."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation


def sparse(x, y):
    return np.array([[x-.2,y,.35],[x,y,1.1],[x+.2,y,1.55]],dtype='f')


def observe_van(tracker, sign=1, speed=0.):
    # 자차가 전진하고 보이는 폭이 달라져도 가까운 옆면은 같은 위치다.
    for i,width in enumerate([1.85,2.7,2.,2.65]):
        t = i*.05
        x,y,z = np.mgrid[-2.8:2.8:17j, 0:width:9j, .3:2.45:7j]
        cloud = np.column_stack([15+(speed-6)*t+x.ravel(),sign*(2+y.ravel()),z.ravel()])
        van, = tracker.detect(cloud,t,[6*t,0.,0.,0.])
        assert van['classification']=='VEHICLE'


@pytest.mark.parametrize('sign',[-1,1])
def test_fragment_and_person_beyond_van(sign):
    tracker = Tracker()
    observe_van(tracker,sign)
    cloud = np.vstack([sparse(15,2*sign),sparse(19,2*sign)])
    # 자차의 방향이 바뀐 다음에도 지도 기준 같은 옆면만 걸러야 한다.
    cloud[:,:2] = (cloud[:,:2]-[1.2,0.]) @ rotation(.23)
    result = tracker.detect(cloud,.2,[1.2,0.,0.,.23])
    fragment,person = sorted(result,key=lambda o:o['center'][0])
    assert fragment['classification']=='UNKNOWN'
    assert np.allclose(fragment['center'][:2],cloud[1,:2],atol=.001)
    assert person['classification']=='PEDESTRIAN'


@pytest.mark.parametrize('sign',[-1,1])
def test_person_moving_out_from_side(sign):
    tracker = Tracker()
    observe_van(tracker,sign)
    observations = []
    for i in range(3):
        cloud = sparse(15,sign*(2-.05*i))
        obj, = tracker.detect(cloud,.2+.05*i,[0.,0.,0.,0.])
        observations.append(obj)
    assert len({o['track_id'] for o in observations})==1
    assert observations[0]['classification']=='UNKNOWN'
    assert observations[-1]['velocity_valid']
    assert observations[-1]['classification']=='PEDESTRIAN'


@pytest.mark.parametrize('speed,stamp',[(6.,.2),(0.,.9),(0.,.05)])
def test_moving_expired_or_reset_van(speed, stamp):
    tracker = Tracker()
    observe_van(tracker,speed=speed)
    obj, = tracker.detect(sparse(15,2.),stamp,[0.,0.,0.,0.])
    assert obj['classification']=='PEDESTRIAN'


def test_road_edge_does_not_hide_inward_motion_or_dense_returns():
    class Road:
        def keep(self,xy):
            return xy[:,1]<=3.

    tracker = Tracker(Road())
    for i in range(3):
        cloud = sparse(12,2.98-.05*i)
        obj, = tracker.detect(cloud,.05*i,[0.,0.,0.,0.])
        if i==0:
            assert obj['classification']=='UNKNOWN'
    assert obj['velocity_valid'] and obj['classification']=='PEDESTRIAN'
    dense = np.vstack([sparse(12,y) for y in [2.8,2.9,3.]])
    person, = Tracker(Road()).detect(dense,0.,[0.,0.,0.,0.])
    assert person['classification']=='PEDESTRIAN'
