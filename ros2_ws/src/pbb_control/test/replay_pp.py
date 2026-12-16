"""기존 두 기록의 경로, 위치와 목표 속도로 제어 명령을 다시 계산한다."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter

from pbb_control.core import compute_control
from pbb_control.longitudinal import SpeedPI
from samples import inputs, stamp


def replay(folder):
    with (folder / 'telemetry.csv').open() as f:
        rows = list(csv.DictReader(f))
    ready = json.loads((folder / 'ready.json').read_text())
    route = json.loads((folder / 'route.json').read_text())['points']
    plans = {}
    if (folder / 'planning.jsonl').exists():
        for line in (folder / 'planning.jsonl').read_text().splitlines():
            plan = json.loads(line)
            plans[plan['plan_id']] = plan
    positions = [(float(r['carla_x_m']), -float(r['carla_y_m'])) for r in rows]
    pi = SpeedPI()
    counts = Counter()
    pairs = []
    historical_pi = SpeedPI()
    for i, row in enumerate(rows):
        t, wall = float(row['sim_time']), float(row['wall_time'])
        x, y = positions[i]
        a, b = positions[max(i-1, 0)], positions[min(i+1, len(rows)-1)]
        yaw = math.atan2(b[1]-a[1], b[0]-a[0])
        progress = float(row['route_progress_m'])
        j = min(range(len(route)), key=lambda k: abs(route[k]['s_m']-progress))
        path = [(p['x'], p['y']) for p in route[max(0, j-2):j+42]]
        plan, odom = inputs(t, float(row['speed_mps']), x, y, yaw, path,
                            float(row['target_kmh'])/3.6)
        received = wall
        if plans:
            data = plans.get(int(row['source_plan_id']))
            if not data:
                plan = None
            else:
                plan.header.stamp = stamp(data['stamp'])
                plan.valid_for = stamp(data['valid_for_s'])
                plan.mode = data['mode']
                plan.target_speed_mps = data['target_speed_mps']
                plan.emergency_stop = data['emergency_stop']
                received -= t - data['stamp']
        elif plan.target_speed_mps == 0.:
            plan.mode = plan.STOP
        gas, brake, steer, reason = compute_control(
            plan, odom, t, received, wall, wall, ready['wheelbase_m'],
            ready['max_steer_angle_rad'], max_speed=14., speed_controller=pi,
            steering_curve=ready['steering_curve_kmh'])
        counts[reason] += 1
        assert 0 <= gas <= 1 and 0 <= brake <= 1 and gas*brake == 0 and abs(steer) <= .4
        # 따로 PI에만 과거 목표를 전부 넣어 상한 초과에 따른 적분 초기화 영향을 분리한다.
        if plan and plan.target_speed_mps > 0 and t - plan.header.stamp.sec - plan.header.stamp.nanosec*1e-9 < .25:
            g, b = historical_pi.step(plan.target_speed_mps, float(row['speed_mps']), t)
        else:
            historical_pi.reset()
            g, b = 0., 1.
        if row['reason'].startswith('tracking') and reason.startswith('tracking'):
            pairs.append((float(row['steer']), steer, float(row['throttle'])-float(row['brake']),
                          gas-brake, g-b))
        if row['reason'] in ('planning_emergency_stop', 'planning_expired', 'planning_wall_timeout'):
            counts['old_emergency_or_stale'] += 1
            counts['full_brake_match'] += int(brake == 1 and float(row['brake']) == 1)
    print(folder.name, len(rows), counts)
    for phase in ('COMMAND_EMERGENCY', 'PLANNING_DROPOUT'):
        decel = [(float(a['speed_mps'])-float(b['speed_mps']))/
                 (float(b['sim_time'])-float(a['sim_time']))
                 for a, b in zip(rows, rows[1:]) if a['phase'] == phase
                 and float(a['brake']) >= .99 and float(b['speed_mps']) > 1.]
        if decel:
            print(phase, 'full brake, samples', len(decel), 'median m/s²', round(median(decel), 3))
    for name, idx, right in [('steer', 0, 1), ('pedal', 2, 3), ('PI_history_only', 2, 4)]:
        old_new = [(p[idx], p[right]) for p in pairs]
        active = [(a, b) for a, b in old_new if abs(a) >= .01]
        print(name, 'pairs', len(pairs), 'sign', sum(a*b > 0 for a, b in active), '/', len(active),
              'mean_abs_old/new %.5f %.5f MAE %.5f' % (
                  mean(abs(a) for a, b in old_new), mean(abs(b) for a, b in old_new),
                  mean(abs(a-b) for a, b in old_new)))


if __name__ == '__main__':
    for run in ('024221_231708', '025400_159868'):
        replay(Path('../pp/runs/control_20261202_' + run))
