"""주행 기록에서 영상별로 V2I와 카메라 신호를 비교한다."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path


def scores(paths):
    groups = defaultdict(Counter)
    for path in paths:
        seen = set()
        with path.open() as stream:
            for i,line in enumerate(stream):
                row = json.loads(line)
                cam = row['camera_light']
                radio = row.get('camera_reference',row['v2x_light'])
                sid = cam['signal_id']
                key = (sid,cam.get('stamp',row.get('stamp',i)))
                if not sid or key in seen or radio['signal_id']!=sid:
                    continue
                ref = radio['state']
                if ref not in ('RED','GREEN','YELLOW') or not radio.get('valid',True):
                    continue
                if 'stamp' in cam and 'stamp' in radio and abs(cam['stamp']-radio['stamp'])>.25:
                    continue
                seen.add(key)
                pred = cam['state'] if cam.get('valid',True) else 'UNKNOWN'
                d = row.get('distance_m',cam.get('distance_m'))
                band = ('미상' if d is None else '0~20' if d<20 else '20~40' if d<40 else '40~60')
                for group in ('전체',f'신호 {sid}',f'상태 {ref}',f'{sid} {ref}',f'거리(m) {band}'):
                    c = groups[group]
                    c['n'] += 1
                    c[pred] += 1
                    c['correct'] += pred==ref
                    c['swap'] += {pred,ref}=={'RED','GREEN'}
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('paths',type=Path,nargs='+')
    groups = scores(parser.parse_args().paths)
    print('구분 | 표본 | RED YELLOW GREEN UNKNOWN | 정확도 | 판정률 | UNKNOWN 비율 | 적녹 혼동')
    for name,c in sorted(groups.items()):
        n = c['n']
        u = c['UNKNOWN']/n
        print(f"{name} | {n} | {c['RED']} {c['YELLOW']} {c['GREEN']} {c['UNKNOWN']} | "
              f"{c['correct']/n:.1%} | {1-u:.1%} | {u:.1%} | {c['swap']}")
    if not groups:
        print('비교 가능한 V2I 관측 없음')


if __name__=='__main__':
    main()
