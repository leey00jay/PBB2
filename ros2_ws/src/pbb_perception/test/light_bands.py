import sys
from pathlib import Path
import json
from collections import Counter,defaultdict
from pbb_perception.replay import rows


def bands(folder,output):
    config = json.loads(Path('config/traffic_lights.json').read_text())
    stops = {str(s['opendrive_id']):s['route_s_stop_line'] for s in config['lights']}
    odom = {r['stamp']:r['route_s'] for r in rows(folder,'odometry')}
    truth = {r['stamp']:{str(s['opendrive_id']):s['state'] for s in r['traffic_lights']}
             for r in rows(folder,'groundtruth')}
    counts = defaultdict(Counter)
    seen = set()
    with output.open() as stream:
        for row in map(json.loads,stream):
            light = row.get('camera_light',row['traffic_light'])
            t,sid = light['stamp'],light['signal_id']
            if not sid or t in seen:
                continue
            seen.add(t)
            d = stops[sid]-odom[t]
            c = counts['0~20' if d<20 else '20~40' if d<40 else '40~60']
            ref = truth[t][sid]
            c['n'] += 1
            c['correct'] += ref==light['state']
            c['unknown'] += light['state']=='UNKNOWN'
            c['swap'] += {ref,light['state']}=={'RED','GREEN'}
    print(folder.name,dict(counts))


if __name__=='__main__':
    bands(Path(sys.argv[1]),Path(sys.argv[2]))
