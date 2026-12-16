"""자차 기록에서 yaw 차분을 IMU 대신 사용해 평상시 감지 빈도를 살핀다."""
import csv
import json
import math
from pathlib import Path

from bicycle import CONFIG, L
from samples import Obj, inputs, stamp
from pbb_control.core import compute_control
from pbb_control.slip import SlipControl


def replay(folder):
    with (folder / 'telemetry.csv').open() as f:
        telemetry = list(csv.DictReader(f))
    route = json.loads((folder / 'route.json').read_text())['points']
    states = (folder / 'ground_truth/vehicle_states.jsonl').read_text().splitlines()
    slip = SlipControl(False, **CONFIG['slip'])
    previous = None
    samples = []
    for row, line in zip(telemetry, states, strict=True):
        state = json.loads(line)
        t = state['timestamp']
        assert abs(t-float(row['sim_time'])) < 1e-5
        mat = state['T_map_from_base_link']
        yaw = math.atan2(mat[1][0], mat[0][0])
        vx, vy, _ = state['velocity_map_mps']
        v = math.hypot(vx, vy)
        if previous is not None and 2.5 <= v <= 9.:
            delta = yaw - previous[1]
            r = math.atan2(math.sin(delta), math.cos(delta))/(t-previous[0])
            s = float(row['route_progress_m'])
            j = min(range(len(route)), key=lambda k: abs(route[k]['s_m']-s))
            path = [(p['x'], p['y']) for p in route[max(0, j-2):j+42]]
            plan, odom = inputs(t, vx*math.cos(yaw)+vy*math.sin(yaw),
                                mat[0][3], mat[1][3], yaw, path, target=v)
            odom.twist.twist.linear.y = vy*math.cos(yaw)-vx*math.sin(yaw)
            imu = Obj(header=Obj(stamp=stamp(t), frame_id='base_link'), angular_velocity=Obj(z=r))
            details = {}
            compute_control(plan, odom, t, t, t, t, L, CONFIG['max_steer_angle_rad'],
                            steering_curve=CONFIG['steering_curve_kmh'],
                            slip=slip, imu=imu, imu_received=t, details=details)
            samples.append(details)
        else:
            slip.reset()
        previous = t, yaw
    print(folder, len(samples), 'SLIP', sum(r['slip_state'] == 'SLIP' for r in samples))
    for key in ('yaw_error_rad_s', 'beta_rad'):
        values = sorted(abs(r[key]) for r in samples)
        print(key, 'p95 %.5f max %.5f' % (values[int(.95*len(values))], values[-1]))


if __name__ == '__main__':
    for name in ('capture_day', 'capture_rain_night'):
        replay(Path('data') / name)
