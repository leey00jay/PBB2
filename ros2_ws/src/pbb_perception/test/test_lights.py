from collections import Counter
import time
from captures import root,images,json,np,cv2
from pbb_perception.lights import Lights, project

camera = json.loads((root/'config/perception.json').read_text())['camera']


def test_lights(tmp_path):
    d = tmp_path/'config'
    d.mkdir()
    (d/'route.json').write_text(json.dumps(dict(points=[
        dict(x=i,y=0,s=i,road_id=1,lane_id=-1) for i in range(100)])))
    signal = dict(opendrive_id='87',stop_line=[20,0,0],heads=[[25.6,0,5.7]],road_id=1,lane_id=-1)
    (d/'traffic_lights.json').write_text(json.dumps([signal]))
    det = Lights(tmp_path,camera)
    pose = [0,0,0,0]
    assert np.allclose(project(signal['heads'][0],pose,camera),(480,190,20))
    im = np.zeros((540,960,3),np.uint8)
    for i,(bgr,state) in enumerate([((0,0,255),'RED'),((0,180,255),'YELLOW'),((0,255,0),'GREEN')]):
        im.fill(0)
        cv2.circle(im,(480,183+i*7),4,bgr,-1)
        assert not det.detect(im,i*.2,pose)['valid']
        assert det.detect(im,i*.2+.1,pose)['state']==state
    assert not det.detect(im,1,[25,0,0,0])['relevant_to_ego']


if __name__=='__main__':
    for folder in sorted((root/'data').glob('capture_*')):
        det = Lights(folder,camera)
        states = [json.loads(line) for line in (folder/'ground_truth/vehicle_states.jsonl').read_text().splitlines()]
        poses = {s['frame']:np.array(s['T_map_from_base_link']) for s in states}
        times,counts = [],Counter()
        for r,im in images(folder):
            m = poses[r['frame']]
            pose = [*m[:3,3],np.arctan2(m[1,0],m[0,0]),np.arcsin(m[2,0])]
            start = time.perf_counter()
            out = det.detect(im,r['timestamp'],pose)
            times.append((time.perf_counter()-start)*1000)
            if out['relevant_to_ego']:
                counts[out['state']]+=1
        print(folder.name,len(times),counts,np.mean(times),max(times))


def test_housing():
    from pbb_perception.lights import color
    im = np.zeros((540,960,3),np.uint8)
    cv2.rectangle(im,(475,175),(485,205),(0,220,255),-1)
    assert color(im,(480,190,20)) is None
