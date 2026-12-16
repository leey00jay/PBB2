import time
import math
import cv2
import pytest
from captures import root, np, json
from pbb_perception.lidar import Tracker, rotation, fit_rectangle


def surface(x,y,length,width):
    a,b,c = np.mgrid[-.5:.51:.05,-.5:.51:.1,.3:1.8:.3]
    return np.column_stack([x+a.ravel()*length,y+b.ravel()*width,c.ravel()])


def test_motion():
    tracker = Tracker()
    for i in range(8):
        t = .05*i
        cloud = np.vstack([surface(22-16*t,0,4,2),surface(-80,0,4,2),
                           surface(10-8*t,2-t,.6,.4),surface(101+5,0,4,2),
                           surface(0,0,4,2),np.zeros((500,3))])
        obs = tracker.detect(cloud,t,[8*t,0,0,0])
        assert len(obs)==3
        assert all(o['velocity_valid']==(i>=2) for o in obs)
        if i==0:
            ids = [o['track_id'] for o in obs]
        assert ids == [o['track_id'] for o in obs]
    assert [o['classification'] for o in obs]==['VEHICLE','PEDESTRIAN','VEHICLE']
    assert np.allclose([o['velocity_mps'][:2] for o in obs],[[8,0],[0,-1],[-8,0]],atol=.001)


if __name__=='__main__':
    for folder in sorted((root/'data').glob('capture_*')):
        times,errors = [],[]
        for i,line in enumerate((folder/'ground_truth/vehicle_states.jsonl').read_text().splitlines()):
            row = json.loads(line)
            mat = np.array(row['T_map_from_base_link'])
            yaw = np.arctan2(mat[1,0],mat[0,0])
            pose = [*mat[:3,3],yaw]
            if i%8==0:
                tracker = Tracker()
                world = surface(16,0,4,2)
                world[:,:2] = world[:,:2]@rotation(yaw).T+mat[:2,3]
            cloud = world.copy()
            cloud[:,:2] = (cloud[:,:2]-mat[:2,3])@rotation(yaw)
            t = time.perf_counter()
            obs = tracker.detect(cloud,row['timestamp'],pose)
            times.append(1000*(time.perf_counter()-t))
            if obs and obs[0]['velocity_valid']:
                errors.append(np.linalg.norm(obs[0]['velocity_mps']))
        print(folder.name,len(times),len(errors),np.mean(errors),np.mean(times),max(times))


def test_wall_and_jump():
    wall = np.vstack([surface(i,5,4,.2) for i in range(-20,21,4)])
    obs = Tracker().detect(wall,0,[0,0,0,0])
    assert obs and all(o['size_m'][0]<=2.01 for o in obs)
    assert all(o['classification']=='UNKNOWN' for o in obs)
    tracker = Tracker()
    for i in range(4):
        small = surface(15,i,.4,.3)
        obs = tracker.detect(small,i*.05,[0,0,0,0])
    assert not obs[0]['velocity_valid']


def test_prediction_expiry():
    tracker = Tracker()
    car = surface(12,0,4,2)
    for i in range(10):
        seen = tracker.detect(car,i*.05,[0,0,0,0])
    empty = np.zeros((10,3))
    gap = tracker.detect(empty,.55,[0,0,0,0])
    assert gap[0]['track_id']==seen[0]['track_id']
    assert not tracker.detect(empty,1.,[0,0,0,0])
    behind = tracker.detect(empty,4.,[32,0,0,0])
    assert len(behind)==1 and not behind[0]['velocity_valid']
    assert np.allclose(behind[0]['center'][:2],[-20,0])
    assert not tracker.detect(empty,20.,[32,0,0,0])


def test_road():
    from pbb_perception.road import Road
    road = Road()
    route = json.loads((root/'config/route.json').read_text())['points']
    xy = np.array([[r['x'],r['y']] for r in route])
    assert road.keep(xy).all()
    assert not road.keep(np.array([[500,500],[-450,10]])).any()


def test_braking_pitch():
    cloud = surface(22,0,8,7)
    pitch = -.03
    cloud[:,2] = -cloud[:,0]*np.tan(pitch)
    assert not Tracker().detect(cloud,1,[0,0,0,0,pitch])


def test_person_next_to_van():
    van = surface(15,0,5.6,2)
    van[:,2] *= 1.55
    person = np.array([[15.,2.,.4],[15.,2.,1.1],[15.,2.,1.8]])
    obs = Tracker().detect(np.vstack([van,person]),0,[0,0,0,0])
    assert sorted(o['classification'] for o in obs)==['PEDESTRIAN','VEHICLE']


@pytest.mark.parametrize('yaw',[0.,.4,-.75])
def test_partial_vehicle_faces_keep_free_corridor(yaw):
    # 모서리가 가려진 두 면. 실제 가장 가까운 면은 y=-2m다.
    xy = np.vstack([
        np.column_stack([np.linspace(10.5,13.8,40),np.full(40,-2.)]),
        np.column_stack([np.full(20,10.),np.linspace(-2.5,-3.9,20)])]).astype(np.float32)
    if yaw==0:
        assert cv2.boxPoints(cv2.minAreaRect(xy))[:,1].max()>-1.2
    observed = (xy @ rotation(yaw).T).astype(np.float32)
    center,size,angle = fit_rectangle(observed)
    fitted_yaw = math.radians(angle)
    local = (observed-center) @ rotation(fitted_yaw)
    assert np.all(np.abs(local)<=np.asarray(size)/2+1e-5)
    corners = cv2.boxPoints((center,size,angle)) @ rotation(yaw)
    assert corners[:,1].max()<=-1.95
    assert np.allclose(np.mean(corners,axis=0),[11.9,-2.95],atol=.04)
