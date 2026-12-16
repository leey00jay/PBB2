"""S2 빙판 물리 실측: 마른 노면과 빙판(마찰 상자)에서 최대 감속·횡가속 비교.

차는 단순 경로 추종(정답 위치)으로 몬다. 차를 강제로 돌리지 않는다.
실행: tools/carla_lock.sh world python -m pbb_world.friction_test --port 2200
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

from .carla_server import start_server, wait_server, stop_process
from .convert import yaw_to_map
from .props import friction_box
from .route_geometry import load_route, RouteTracker
from .simple_drive import PathFollower, carla_path_from_map
from .world_setup import (connect, prepare_world, clear_parked_map_vehicles, spawn_ego,
                          carla_transform_at, vehicle_geometry, destroy_actors)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path, value):
    """이미 이 실행이 소유한 자료 폴더 안의 JSON만 교체한다."""
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def create_artifact_dir(out):
    """기존 결과/자료 폴더가 있으면 거부. 서버를 시작하기 전에 호출한다."""
    out = Path(out).absolute()
    data_dir = out.with_name(out.stem + '_data')
    if out.exists() or out.is_symlink() or data_dir.exists() or data_dir.is_symlink():
        raise FileExistsError(f'기존 실측 자료를 덮어쓸 수 없음: {out} / {data_dir}')
    data_dir.mkdir(parents=True)   # 같은 --out으로 동시 실행해도 하나만 성공
    try:
        with out.open('x') as f:
            f.write(json.dumps({'status': 'PREPARED', 'data_dir': str(data_dir)}) + '\n')
    except BaseException:
        data_dir.rmdir()         # 방금 만든 빈 폴더만 정리
        raise
    return out, data_dir


def write_summary(out, data_dir, summary):
    # 임시 파일도 독점한 자료 폴더 안에 둔다.
    tmp = data_dir / 'summary.pending.json'
    tmp.write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(out)


class TrialWriter:
    """각 틱을 바로 기록한다. 중간 실패도 이미 기록한 시간열은 남긴다."""
    def __init__(self, folder, metadata):
        self.folder = Path(folder)
        self.folder.mkdir()
        self.metadata = dict(metadata, status='RUNNING', started=utc_now(), samples=0)
        self.stream = (self.folder / 'samples.jsonl').open('x', buffering=1)
        write_json(self.folder / 'metadata.json', self.metadata)

    def update(self, **values):
        self.metadata.update(values)
        write_json(self.folder / 'metadata.json', self.metadata)

    def append(self, row):
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        self.metadata['samples'] += 1

    def finish(self, summary):
        self.update(status='COMPLETED', summary=summary)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stream.close()
        if exc is not None:
            self.metadata.update(status='ERROR', error=f'{exc_type.__name__}: {exc}')
        elif self.metadata['status'] == 'RUNNING':
            self.metadata['status'] = 'INCOMPLETE'
        self.update(finished=utc_now())


def control_record(control):
    return {'throttle': float(control.throttle), 'brake': float(control.brake),
            'steer': float(control.steer), 'hand_brake': bool(control.hand_brake),
            'reverse': bool(control.reverse), 'gear': int(control.gear)}


def world_metadata(world):
    settings, weather = world.get_settings(), world.get_weather()
    return {'map': 'Town10HD', 'server_map': world.get_map().name,
            'simulation': {name: getattr(settings, name) for name in
                ('synchronous_mode', 'fixed_delta_seconds', 'substepping', 'max_substep_delta_time', 'max_substeps')},
            'weather': {name: float(getattr(weather, name)) for name in
                ('cloudiness', 'precipitation', 'precipitation_deposits', 'wind_intensity', 'sun_azimuth_angle',
                 'sun_altitude_angle', 'fog_density', 'fog_distance', 'fog_falloff', 'wetness',
                 'scattering_intensity', 'mie_scattering_scale', 'rayleigh_scattering_scale') if hasattr(weather, name)}}


def run_once(world, tracker, route, kind, friction, ice_s, v_target=30 / 3.6, writer=None):
    """kind: 'brake' (직선에서 최대 제동) 또는 'curve' (곡선을 일정 속도로)."""
    import carla
    if kind == 'brake':
        start_s, event_s, end_s = 266.0, 305.0, 345.0
    else:
        start_s, event_s, end_s = ice_s[0] - 45.0, ice_s[0], ice_s[1] + 15.0
    tracker.reset_to_s(start_s)
    x, y, yaw, raw = tracker.point_at(start_s)
    ego = spawn_ego(world, carla_transform_at((x, y, yaw), raw['z']), role='friction_test')
    box = None
    box_geometry = None
    s0, s1 = (event_s - 5, end_s) if kind == 'brake' else ice_s
    if friction is not None:
        box, box_geometry = friction_box(world, tracker, s0, s1, friction)
    wb, ms, curve = vehicle_geometry(ego)
    if writer is not None:
        physics = ego.get_physics_control()
        writer.update(**world_metadata(world),
            vehicle={'blueprint': ego.type_id, 'wheelbase_m': wb, 'max_steer_angle_rad': ms,
                     'steering_curve_kmh': curve, 'mass_kg': physics.mass,
                     'wheel_tire_friction': [w.tire_friction for w in physics.wheels]},
            test={'kind': kind, 'friction': friction, 'route_start_s': start_s, 'event_s': event_s,
                  'route_end_s': end_s, 'ice_route_s': list(ice_s),
                  'friction_box_route_s': [s0, s1] if box is not None else None,
                  'comparison_window_s': [s0, s1], 'friction_box_map_xy_yaw_half_extents': box_geometry,
                  'target_speed_mps': v_target, 'max_ticks': 600,
                  'speed_initialization': 'set_target_velocity once after initial world.tick',
                  'driver': 'PathFollower; groundtruth position; no pbb_control/slip compensation'})
    f = PathFollower(carla_path_from_map(route['points']), wheelbase=wb, max_steer_rad=ms)
    f.i = tracker.index
    # 출발 전에 목표 속도로 맞춤 (가속 구간을 줄이려고 처음 속도를 줌)
    fwd = ego.get_transform().get_forward_vector()
    world.tick()
    ego.set_target_velocity(carla.Vector3D(x=fwd.x * v_target, y=fwd.y * v_target, z=0))
    rows = []
    braking = False
    applied = control_record(ego.get_control()) if writer is not None else None
    exit_reason = 'tick_limit'
    for _ in range(600):
        snap = world.get_snapshot()
        st = snap.find(ego.id)
        tf, v, a = st.get_transform(), st.get_velocity(), st.get_acceleration()
        myaw = yaw_to_map(tf.rotation.yaw)
        mx, my = tf.location.x, -tf.location.y
        s, cte = tracker.locate(mx, my)
        speed = math.hypot(v.x, v.y)
        ax = math.cos(myaw) * a.x + math.sin(myaw) * (-a.y)
        ay = -math.sin(myaw) * a.x + math.cos(myaw) * (-a.y)
        vx = math.cos(myaw) * v.x + math.sin(myaw) * (-v.y)
        vy = -math.sin(myaw) * v.x + math.cos(myaw) * (-v.y)
        beta = math.degrees(math.atan2(vy, max(0.5, abs(vx))))
        _, _, path_yaw, _ = tracker.point_at(s)
        head = math.degrees(math.atan2(math.sin(myaw - path_yaw), math.cos(myaw - path_yaw)))
        wz = -math.radians(st.get_angular_velocity().z)
        row = dict(t=snap.timestamp.elapsed_seconds, s=s, speed=speed, ax=ax, ay=ay, beta=beta,
                   cte=cte, head=head, wz=wz, frame=snap.frame, x=mx, y=my, z=tf.location.z,
                   yaw=myaw, vx=vx, vy=vy, vz=v.z, az=a.z,
                   control_applied=applied, control_next=None)
        rows.append(row)
        if s >= end_s or (braking and speed < 0.1):
            exit_reason = 'route_end' if s >= end_s else 'stopped'
            if writer is not None:
                writer.append(row)
            break
        steer = f.steer(tf.location.x, tf.location.y, tf.rotation.yaw, speed)
        if kind == 'brake' and s >= event_s:
            braking = True
        if braking:
            command = carla.VehicleControl(throttle=0.0, brake=1.0, steer=steer)
        else:
            th, br = f.pedals(v_target, speed)
            command = carla.VehicleControl(throttle=th, brake=br, steer=steer)
        ego.apply_control(command)
        if writer is not None:
            row['control_next'] = control_record(command)
            writer.append(row)
            applied = row['control_next']
        world.tick()
    destroy_actors([box, ego])
    world.tick()
    if writer is not None:
        entry = next((r for r in rows if r['s'] >= event_s), None)
        writer.update(sample_loop_end=exit_reason, observed_start_speed_mps=rows[0]['speed'],
                      measured_entry_speed_mps=entry['speed'] if entry else None)
    if kind == 'brake':
        br = [r for r in rows if r['s'] >= event_s]
        b0 = br[0] if br else rows[-1]
        return {'kind': kind, 'friction': friction, 'brake_speed_kmh': round(b0['speed'] * 3.6, 1),
                'max_decel_mps2': round(-min(r['ax'] for r in br), 2) if br else None,
                'mean_decel_mps2': round(b0['speed'] / max(0.05, br[-1]['t'] - b0['t']), 2) if br else None,
                'stop_distance_m': round(br[-1]['s'] - b0['s'], 1) if br else None,
                'stopped': rows[-1]['speed'] < 0.1}
    cur = [r for r in rows if ice_s[0] <= r['s'] <= ice_s[1] + 10]
    return {'kind': kind, 'friction': friction,
            'entry_speed_kmh': round(cur[0]['speed'] * 3.6, 1) if cur else None,
            'max_lat_acc_mps2': round(max(abs(r['ay']) for r in cur), 2) if cur else None,
            'max_sideslip_deg': round(max(abs(r['beta']) for r in cur), 2) if cur else None,
            'max_cross_track_m': round(max(abs(r['cte']) for r in cur), 2) if cur else None,
            'max_heading_err_deg': round(max(abs(r['head']) for r in cur), 1) if cur else None,
            'min_speed_kmh': round(min(r['speed'] for r in cur) * 3.6, 1) if cur else None,
            'finished': rows[-1]['s'] >= end_s - 1}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=2200)
    ap.add_argument('--frictions', default='0.6,0.35,0.25,0.15')
    ap.add_argument('--out', default='runs/world/friction_test.json')
    args = ap.parse_args(argv)
    values = [float(v) for v in args.frictions.split(',')]
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        ap.error('--frictions에는 유한한 양수 목록이 필요함')
    root = Path.cwd()
    out, data_dir = create_artifact_dir(args.out)
    config_dir = data_dir / 'config'
    config_dir.mkdir()
    hashes = {}
    for name in ('route.json', 'scenario.json'):
        source = root / 'config' / name
        shutil.copyfile(source, config_dir / name)
        hashes[name] = hashlib.sha256((config_dir / name).read_bytes()).hexdigest()
    # 시험도 이 사본을 읽어, 기록한 설정과 실제 사용 설정이 달라지지 않게 한다.
    route = load_route(config_dir / 'route.json')
    sc = json.loads((config_dir / 'scenario.json').read_text())
    ice_s = (sc['S2_ice']['s_start'], sc['S2_ice']['s_end'])
    source_dir = data_dir / 'source'
    source_dir.mkdir()
    source_hashes = {}
    for name in ('friction_test.py', 'props.py', 'simple_drive.py', 'world_setup.py'):
        shutil.copyfile(Path(__file__).with_name(name), source_dir / name)
        source_hashes[name] = hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
    manifest = {'status': 'PREPARED', 'started': utc_now(), 'args': vars(args),
                'config_sha256': hashes, 'source_sha256': source_hashes,
                'coordinate_frame': 'map x=CARLA x,y=-CARLA y,yaw=-CARLA yaw radians',
                'units': 'm, s, m/s, m/s^2, rad; head/beta are degrees; steer is CARLA normalized',
                'control_timing': 'control_applied: command held at sample; control_next: command sent before following tick',
                'frictions': [None] + values, 'trials': []}
    write_json(data_dir / 'manifest.json', manifest)
    proc = None
    world = original = None
    results = []
    try:
        proc = start_server(args.port, data_dir / 'server', headless=True)
        wait_server(args.port, proc)
        client = connect(args.port)
        world, original = prepare_world(client)
        parking = clear_parked_map_vehicles(world)
        manifest.update(status='RUNNING', **parking,
                        carla_server_version=client.get_server_version(),
                        carla_client_version=client.get_client_version(), **world_metadata(world))
        write_json(data_dir / 'manifest.json', manifest)
        tracker = RouteTracker(route['points'])
        values = [None] + values
        for kind in ('brake', 'curve'):
            for fr in values:
                name = f'{len(results):02d}_{kind}_{"dry" if fr is None else format(fr, "g")}'
                manifest['trials'].append(name)
                write_json(data_dir / 'manifest.json', manifest)
                with TrialWriter(data_dir / name, {'kind': kind, 'friction': fr}) as writer:
                    r = run_once(world, tracker, route, kind, fr, ice_s, writer=writer)
                    writer.finish(r)
                r = dict(r, trial_dir=name, samples_file=f'{name}/samples.jsonl', metadata_file=f'{name}/metadata.json')
                results.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
        manifest['status'] = 'COMPLETED'
    except BaseException as exc:
        manifest.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if world is not None and original is not None:
            try:
                world.apply_settings(original)
            except RuntimeError:
                pass
        stop_process(proc)
        manifest['finished'] = utc_now()
        write_json(data_dir / 'manifest.json', manifest)
        write_summary(out, data_dir, {'status': manifest['status'], 'data_dir': str(data_dir), 'ice_s': ice_s,
            'note': 'friction None = 마른 노면(기본 타이어 마찰). 이 자료는 slip 보정 끔/켬 비교가 아님.',
            'results': results})
        print('CARLA 종료', flush=True)


if __name__ == '__main__':
    main()
