"""probe_brake5의 저속 타력 감속과 제동 잠김을 반영한 20 Hz 직선 모형."""
from collections import deque
import math

from samples import inputs


def reroll(speeds):
    """0.2 m/s 이하까지 떨어졌다가 0.4 m/s를 다시 넘는 횟수."""
    halted = False
    count = 0
    for v in speeds:
        if v <= .2:
            halted = True
        if halted and v > .4:
            count += 1
            halted = False
    return count


def simulate(fn, pi, first, cap, previous, updates, delay, drag, lock, trace=None):
    """실제 접근 초기값에서 출발한다. updates는 목표 재선택 때의 앞뒤 이동량이다."""
    v, d, t = first['speed_mps'], first['stop_remaining_m'], first['stamp']
    pending = deque([previous]*delay)
    speeds = []
    first_brake = None
    mid = high = 0
    locked = False
    for i in range(400):
        d += updates.get(i, 0.)
        plan, odom = inputs(t, v, target=min(cap, math.sqrt(3.*max(0., d))),
                            path=[(0, 0), (10, 0)])
        plan.mode = getattr(plan, first['mode'])
        plan.stop_target_valid = True
        plan.stop_target.x = d+(3.2 if plan.mode == plan.STOP else .8)
        gas, brake, _, why = fn(plan, odom, t, t, t, t, speed_controller=pi)
        assert not gas*brake
        if brake:
            mid += int(4 <= v*3.6 < 16)
            high += int(v*3.6 >= 16)
            if first_brake is None:
                first_brake = v*3.6
        if trace is not None:
            trace.append((round(t, 2), round(d, 3), round(v, 3), round(gas, 3), round(brake, 3), why))
        pending.append((gas, brake))
        gas, brake = pending.popleft()
        speeds.append(v)
        # 무가속 6.8~8.3 km/h에서 약 1.1 m/s², 1~3 km/h에서 속도의 약 .9배.
        # 2~4 m/s 사이는 기존 고속 모형으로 선형 연결한다.
        coast = min(.9*v, drag)+max(0., min(1., (v-2.)/2.))*(3.-drag)
        hold = .39+.05*(v-15/3.6)/(15/3.6)
        drive = gas*max(drag, coast)/hold
        locked = bool(brake) and (locked or v*3.6 > 4)
        accel = drive-coast-8*brake
        if locked:
            accel = min(accel, -lock)
        new_v = max(0., v+.05*accel)
        d -= .025*(v+new_v)
        t += .05
        v = new_v
        if i > max(updates, default=0) and len(speeds) > 10 and max(speeds[-10:]) < .01 and brake:
            break
    return dict(error=d, first_kmh=first_brake, mid=mid, high=high, reroll=reroll(speeds),
                stopped=int(v < .01 and bool(brake)), seconds=.05*(i+1))
