"""Raw-point regression for gating only unstable missing-object extrapolation."""
import json

import numpy as np
import pytest

from pbb_perception.lidar import Tracker, rotation


def volume(center, length=4., width=2.):
    a,b,z = np.mgrid[-.5:.51:.05,-.5:.51:.1,.3:1.8:.3]
    return np.column_stack([center[0]+a.ravel()*length,
                            center[1]+b.ravel()*width,z.ravel()]).astype(np.float32)


@pytest.mark.parametrize('kind,initial,velocity,ego_speed,dimensions',[
    ('VEHICLE',[30.,0.],[-4.,0.],5.,[4.,2.]),
    ('VEHICLE',[-20.,0.],[7.,0.],5.,[4.,2.]),
    ('PEDESTRIAN',[10.,3.],[0.,-1.5],3.,[.6,.4]),
])
def test_moving_objects_survive_short_occlusion(kind,initial,velocity,ego_speed,dimensions):
    tracker = Tracker()
    angle = .6
    fixed_rotation = rotation(angle)
    track_id = None
    predicted_count = 0
    for index in range(41):
        t = index*.05
        stamp = 1+t
        center = np.asarray(initial)+np.asarray(velocity)*t
        ego = np.array([ego_speed*t,0.])
        hidden = 10<=index<=11 or 25<=index<=29
        cloud = np.zeros((0,3)) if hidden else volume(center-ego,*dimensions)
        world_ego = ego @ fixed_rotation.T+[100.,-40.]
        objects = tracker.detect(cloud,stamp,[*world_ego,0.,angle,0.])
        assert len(objects)==1
        obj = objects[0]
        json.dumps(obj,allow_nan=False)
        if track_id is None:
            track_id = obj['track_id']
        assert obj['track_id']==track_id
        assert obj['classification']==kind
        assert np.allclose(obj['center'][:2],center-ego,atol=1e-4)
        assert obj['velocity_valid']==(index>=2)
        if index>=2:
            assert np.allclose(obj['velocity_mps'][:2],velocity,atol=1e-4)
        assert (tracker.tracks[track_id][0][-1][0]<stamp)==hidden
        predicted_count += hidden
    assert predicted_count==7  # Separate 0.10 s and 0.25 s gaps, then reacquisition.


def test_ego_rotation_does_not_invalidate_static_prediction():
    tracker = Tracker()
    for index in range(13):
        t = index*.05
        yaw = .6+.3*t
        hidden = index>=10
        cloud = np.zeros((0,3)) if hidden else volume([15.,3.])
        if not hidden:
            cloud[:,:2] = cloud[:,:2] @ rotation(yaw)
        objects = tracker.detect(cloud,1+t,[100.,-40.,0.,yaw])
        assert len(objects)==1
        obj = objects[0]
        assert np.allclose(obj['center'][:2],np.array([15.,3.]) @ rotation(yaw),atol=1e-4)
        if index>=2:
            assert obj['velocity_valid']
            assert np.linalg.norm(obj['velocity_mps'])<1e-4


def test_inconsistent_motion_keeps_short_observation_memory():
    tracker = Tracker()
    centers = ([15.,3.],[15.05,3.01],[15.95,2.4],[16.2,1.9])
    track_id = None
    for index,center in enumerate(centers):
        objects = tracker.detect(volume(center),index*.05,[0.,0.,0.,0.])
        assert len(objects)==1
        obj = objects[0]
        if track_id is None:
            track_id = obj['track_id']
        assert obj['track_id']==track_id
        assert np.allclose(obj['center'][:2],center,atol=1e-4)
        assert obj['velocity_valid']==(index>=2)  # Current observations stay unchanged.
    remembered = tracker.detect(np.zeros((0,3)),.2,[.4,0.,0.,0.])
    assert len(remembered)==1
    assert remembered[0]['track_id']==track_id
    assert not remembered[0]['velocity_valid']
    assert np.allclose(remembered[0]['center'][:2],np.array(centers[-1])-[.4,0.],atol=1e-4)
    assert np.allclose(remembered[0]['velocity_mps'],obj['velocity_mps'])
    assert np.linalg.norm(remembered[0]['velocity_mps'])>5.  # Unknown, not forced stationary.
    assert remembered[0]['confidence']<obj['confidence']
    reacquired = tracker.detect(volume(centers[-1]),.25,[0.,0.,0.,0.])
    assert len(reacquired)==1
    assert reacquired[0]['track_id']==track_id
    assert np.allclose(reacquired[0]['center'][:2],centers[-1],atol=1e-4)

    assert tracker.detect(np.zeros((0,3)),.56,[0.,0.,0.,0.])==[]
