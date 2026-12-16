from captures import root,json,np
from pbb_perception.core import Perception
from pbb_perception.lights import unknown
from pbb_perception.light_score import scores


def test_sources():
    core = Perception(root)
    core.lights.select = lambda pose: ('abc',[])
    core.poses.add(1,[0,0,0,0])
    core.broadcast(.9,'abc','RED')
    core.broadcast(1.1,'abc','YELLOW')
    core.broadcast(1.,'def','GREEN')
    core.light = dict(unknown(.95,'abc'),valid=True,state='GREEN',confidence=.8)
    core.last['front_camera'] = .95
    scan = np.zeros((5,3))
    data = core.process(1.,scan)
    assert data['traffic_light']['source']=='v2x'
    assert data['traffic_light']['stamp']==.9
    assert data['v2x_light']['state']=='RED'
    assert data['camera_light']['state']=='GREEN'
    core.source = 'camera_v2x'
    assert core.process(1.,scan)['traffic_light']['state']=='GREEN'
    core.light = unknown(.95,'abc')
    assert core.process(1.,scan)['traffic_light']['state']=='RED'
    core.source = 'camera'
    assert core.process(1.,scan)['traffic_light']['state']=='UNKNOWN'
    assert not core.received('abc',1.4)['valid']


def test_score(tmp_path):
    path = tmp_path/'scores.jsonl'
    with path.open('w') as f:
        for t,state in [(1,'RED'),(1,'RED'),(2,'UNKNOWN'),(3,'GREEN')]:
            cam = dict(stamp=t,state=state,signal_id='12')
            print(json.dumps(dict(camera_light=cam,v2x_light=dict(cam,state='RED'),
                                  distance_m=t*15)),file=f)
    result = scores([path])
    assert result['전체']['n']==3
    assert result['신호 12']['correct']==1
    assert result['상태 RED']['UNKNOWN']==1
    assert result['거리(m) 40~60']['swap']==1


def test_quaternion():
    from pbb_perception.replay import pose_of
    p = pose_of(dict(x=0,y=0,yaw=0,q=[0,-np.sin(.1),0,np.cos(.1)]))
    assert np.isclose(p[4],.2)
