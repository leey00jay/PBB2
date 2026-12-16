"""주어진 지도 구간을 이용한 오프라인 마찰 민감도 확인."""
import argparse
import bisect
import json
import math
from pathlib import Path

from bicycle import simulate


def route_section(path, start):
    points = json.loads(Path(path).read_text())['points']
    distances = [p['s'] for p in points]

    def sample(s):
        value = start+s
        j = min(len(points)-1, max(1, bisect.bisect_right(distances, value)))
        a, b = points[j-1], points[j]
        f = (value-a['s'])/(b['s']-a['s'])
        yaw = a['yaw']+f*math.remainder(b['yaw']-a['yaw'], 2*math.pi)
        x, y = [a[k]+f*(b[k]-a[k]) for k in ('x', 'y')]
        return x, y, yaw

    return sample


def trial(path, begin, end, mu, enabled):
    start = begin - 25
    section = route_section(path, start)
    rows = simulate(section, mu, enabled, ice=(begin-start, end-start),
                    seconds=(end-start)/7+5.)
    peak = max(r['distance'] for r in rows)
    heading = max(abs(math.remainder(r['heading'], 360.)) for r in rows)
    entered = [r for r in rows if r['slip_state'] == 'SLIP']
    first = 'none' if not entered else '%.2f' % (start+entered[0]['s'])
    print('mu=%.3f on=%d peak_m=%.3f peak_deg=%.2f first_slip_s_m=%s last_s_m=%.1f last_reason=%s'
          % (mu, enabled, peak, heading, first, start+rows[-1]['s'], rows[-1]['reason']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('begin', type=float)
    parser.add_argument('end', type=float)
    args = parser.parse_args()
    for friction in (.9, .16, .14, .13, .12, .10):
        for on in (False, True):
            trial(args.path, args.begin, args.end, friction, on)
