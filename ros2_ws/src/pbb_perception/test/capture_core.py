from collections import Counter
from captures import root,images,json,np
from pbb_perception.core import Perception
from pbb_perception.lights import Lights
from test_lidar import surface

for folder in sorted((root/'data').glob('capture_*')):
    core = Perception(root)
    core.lights = Lights(folder,core.camera)
    frames = iter(images(folder))
    frame = next(frames,None)
    totals = Counter()
    times = []
    cloud = surface(15,0,4,2)
    for line in (folder/'ground_truth/vehicle_states.jsonl').read_text().splitlines():
        row = json.loads(line)
        t = row['timestamp']
        m = np.array(row['T_map_from_base_link'])
        core.poses.add(t,[*m[:3,3],np.arctan2(m[1,0],m[0,0]),np.arcsin(m[2,0])])
        if frame and frame[0]['frame']==row['frame']:
            core.front(t,frame[1])
            frame = next(frames,None)
            totals['front'] += 1
        out = core.process(t,cloud)
        json.dumps(out,allow_nan=False)
        times.append(out['processing_ms'])
        totals['lane'] += out['lane']['valid']
        totals['lidar'] += out['obstacles']['valid']
        totals['failed'] += out['sensors'][0]['status']=='FAILED'
    print(folder.name,len(times),totals,np.mean(times),max(times),flush=True)
