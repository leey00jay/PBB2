"""주차차 사이의 순수 빈 길이별 진입·복귀 가능 여부를 계산한다."""
from pbb_planning.traffic import Box, find_space
from samples import straight

route = straight(length=150)
for offset in (2.7, 2.9, 3.1):
    for gap in range(7, 41):
        cars = [Box(i, 1, front, offset, 2.25, .95, 0., 0.)
                for i, front in enumerate((20., 24.5+gap, 31.5+gap, 38.5+gap, 45.5+gap))]
        spot = find_space(route, cars, 10., True, 20/3.6)
        if spot:
            print('park_d', offset, 'first_gap', gap, 'stop_s', spot[1]-.8)
            break
