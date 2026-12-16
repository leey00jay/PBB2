"""조립 결과의 상자와 처리시간 분포 확인."""
import sys
import json
import numpy as np


def check(path):
    speed,width,count,times = [],[],[],[]
    failed = lanes = 0
    with open(path) as stream:
        for row in map(json.loads,stream):
            objects = row['obstacles']['obstacles']
            speed.extend(abs(o['velocity_mps'][1]) for o in objects if o['velocity_valid'])
            width.extend(max(o['size_m'][:2]) for o in objects)
            count.append(len(objects))
            if 'sensors' in row:
                failed += row['sensors'][0]['status']=='FAILED'
                lanes += row['lane']['valid']
                times.append(row['processing_ms'])
    print(path,len(count),'objects',np.mean(count),'max_vy',max(speed),'max_size',max(width))
    if times:
        print('failed',failed,'lane',lanes,'mean,p95,max',np.mean(times),np.percentile(times,95),max(times))


if __name__=='__main__':
    for path in sys.argv[1:]:
        check(path)
