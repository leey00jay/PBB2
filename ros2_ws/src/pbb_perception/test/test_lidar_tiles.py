"""차량 기준 격자를 가로지르는 정지 표면과 실제 횡단 물체를 구별한다."""
import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation


def panel(start, end, y):
    x,z = np.meshgrid(np.arange(start,end,.11),[.4,.8,1.3])
    return np.column_stack((x.ravel(),np.full(x.size,y),z.ravel()))


def split_and_rejoin(ego, speed, yaw):
    tracker = Tracker()
    objects = []
    for i in range(11):
        t = i*.05
        # 인접한 표면에 붙어 분할된 뒤 다시 원래 크기가 된다.
        span = (6.02,15.97) if 3<=i<8 else (7.6,10.6)
        cloud = panel(*span,.6+speed*t)
        cloud[:,0] -= ego*t
        origin = rotation(yaw) @ [ego*t,0.]
        seen = tracker.detect(cloud,t,[*origin,0.,yaw])
        if not objects:
            key = seen[0]['track_id']
        obj, = [o for o in seen if o['track_id']==key]
        assert obj['classification']==('UNKNOWN' if 3<=i<8 else 'VEHICLE')
        assert np.isclose(obj['center'][1],.6+speed*t,atol=.001)
        objects.append(obj)
    return objects


@pytest.mark.parametrize('ego,yaw',[(1.6,0.),(2.2,.73),(2.75,-1.1)])
def test_moving_grid_does_not_move_parked_surface(ego,yaw):
    observed = split_and_rejoin(ego,0.,yaw)
    assert observed[2]['velocity_valid'] and observed[-1]['velocity_valid']
    for obj in observed:
        if obj['velocity_valid']:
            assert np.allclose(obj['velocity_mps'],0.,atol=.001)


@pytest.mark.parametrize('speed,yaw',[(1.2,0.),(-1.2,.73),(1.5,-1.1)])
def test_transverse_returns_support_motion_even_while_tiled(speed,yaw):
    observed = split_and_rejoin(0.,speed,yaw)
    for i in (2,6,7,10):
        assert observed[i]['velocity_valid']
        assert np.allclose(observed[i]['velocity_mps'],[0.,speed,0.],atol=.001)
