"""신호 접근 차로와 교차로 안 정지선의 진행 거리를 구분한다."""
import json

import numpy as np
import pytest

from captures import root
from pbb_perception.core import Perception
from pbb_perception.lights import Lights


def pose_at(xy,s,position):
    return [np.interp(position,s,axis) for axis in xy.T]+[0.,0.]


def test_stop_line_on_junction():
    lights = Lights(root,{})
    points = json.loads((root/'config/route.json').read_text())['points']
    xy = np.array([[p['x'],p['y']] for p in points])
    s = np.array([p['s'] for p in points])
    lengths = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    assert len(lights.signals)==3
    for light in lights.signals:
        stop = light['route_s_stop_line']
        sid = str(light['opendrive_id'])
        for distance in (60.,50.,18.,3.2,2.,1.,.01,0.,-.1,-.3):
            pose = pose_at(xy,s,stop-distance)
            key,heads = lights.select(pose)
            assert key==sid and heads
            assert lights.distance(pose,key)==pytest.approx(distance,abs=1e-8)
        for position in (stop-60.01,stop+.31,stop+1.):
            assert lights.select(pose_at(xy,s,position))==('',[])
        # 판단은 선의 지도 좌표와 경로 선분의 실측 길이를 쓴다.
        line = light['stop_line']
        i = np.searchsorted(s,stop)-1
        segment = xy[i+1]-xy[i]
        along = np.dot([line['x'],line['y']]-xy[i],segment)/np.linalg.norm(segment)
        for distance in (50.,-.3):
            pose = pose_at(xy,lengths,lengths[i]+along-distance)
            assert lights.select(pose)[0]==sid


def test_approach_lane_and_nearest_signal(tmp_path):
    folder = tmp_path/'config'
    folder.mkdir()
    points = [dict(x=i,y=0,s=i,road_id=8 if i<40 else 9,lane_id=-1) for i in range(80)]
    (folder/'route.json').write_text(json.dumps(dict(points=points)))
    def light(sid,s,lane):
        return dict(stop_line=[s,0.,0.],route_s_stop_line=s,opendrive_id=sid,
                    road_id=8,lane_id=lane,heads=[[50,0,5]])
    signals = [light('other',39,-2),light('later',42,-1),light('first',41.25,-1)]
    (folder/'traffic_lights.json').write_text(json.dumps(signals))
    lights = Lights(tmp_path,{})
    assert lights.select([30.,0.])[0]=='first'
    assert lights.distance([30.,0.],'other') is None
    assert lights.distance([40.7,.5],'first')==pytest.approx(.55)
    assert lights.select([41.55,0.])[0]=='first'
    assert lights.select([41.6,0.])[0]=='later'
    assert lights.select([42.31,0.])==('',[])


def test_v2x_does_not_drop_green_at_lane_end():
    core = Perception(root,'v2x')
    for t,light in enumerate(core.lights.signals,1):
        sid = str(light['opendrive_id'])
        stop = light['route_s_stop_line']
        pose = pose_at(core.lights.xy,core.lights.s,stop+.25)
        core.poses.add(t,pose)
        core.broadcast(t-.05,sid,'GREEN')
        out = core.process(t,None)['traffic_light']
        assert out['signal_id']==sid and out['state']=='GREEN'
        assert out['relevant_to_ego'] and out['valid']
        # 이전 색을 붙들지 않고 실제 수신 유효시간을 지킨다.
        core.poses.add(t+.4,pose)
        expired = core.process(t+.4,None)['traffic_light']
        assert expired['signal_id']==sid and not expired['valid']
