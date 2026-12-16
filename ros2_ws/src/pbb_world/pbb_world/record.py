"""녹화 자료 만들기 (인지·판단 시험용). ROS 없이 파일로만 저장.

자차는 녹화 전용 단순 경로 추종(CARLA 정답 위치 사용)으로 경로를 따라간다.
실행 예: tools/carla_lock.sh world python -m pbb_world.record --name rec_day --weather day
"""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .carla_server import start_server, wait_server, stop_process
from .convert import yaw_to_map, velocity_to_base, angular_z_to_ros, pose_to_map
from .groundtruth import TruthWriter
from .redlight import FirstRedLight, bumper_gap
from .props import spawn_parked_row, spawn_vehicle_at, spawn_walker, lane_path, shoulder_offset, VAN_TYPE
from .route_geometry import load_route, RouteTracker
from .sensors import SensorRig, load_sensor_config, camera_matrix
from .simple_drive import PathFollower, carla_path_from_map
from .world_setup import (connect, prepare_world, clear_parked_map_vehicles, weather_from, carla_transform_at, spawn_ego,
                          vehicle_geometry, destroy_actors)


class FileSink:
    """센서 자료를 녹화 폴더에 저장."""
    def __init__(self, out):
        self.out = out
        (out / 'front').mkdir(parents=True, exist_ok=True)
        (out / 'lidar').mkdir(parents=True, exist_ok=True)
        self.front_index = (out / 'front.jsonl').open('w')
        self.lidar_index = (out / 'lidar.jsonl').open('w')
        self.imu_file = (out / 'imu.jsonl').open('w')
        self.last_lidar_frame = -1
        self.counts = {'front': 0, 'lidar': 0, 'imu': 0}
        self.lidar_points = []

    def on_front(self, frame, stamp, bgr):
        name = f'front/{frame:08d}.png'
        cv2.imwrite(str(self.out / name), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        self.front_index.write(json.dumps({'stamp': round(stamp, 4), 'frame': frame, 'file': name}) + '\n')
        self.counts['front'] += 1

    def on_rear(self, frame, stamp, bgr):
        pass

    def on_lidar(self, frame, stamp, pts):
        name = f'lidar/{frame:08d}.npy'
        np.save(self.out / name, pts.astype(np.float32))
        self.lidar_index.write(json.dumps({'stamp': round(stamp, 4), 'frame': frame, 'file': name,
                                           'points': int(len(pts))}) + '\n')
        self.lidar_points.append(len(pts))
        self.counts['lidar'] += 1
        self.last_lidar_frame = frame

    def on_imu(self, frame, stamp, accel, gyro):
        self.imu_file.write(json.dumps({'stamp': round(stamp, 4), 'frame': frame,
                                        'accel': [round(v, 4) for v in accel],
                                        'gyro': [round(v, 5) for v in gyro]}) + '\n')
        self.counts['imu'] += 1

    def close(self):
        for f in (self.front_index, self.lidar_index, self.imu_file):
            f.close()


def curvature_speed(tracker, s, v_max, lat_acc=2.0, look=25.0):
    """앞쪽 곡률로 속도 제한."""
    vmin = v_max
    for k in range(0, int(look), 2):
        i = tracker.index_at(s + k)
        j = min(i + 3, len(tracker.yaw) - 1)
        if j <= i:
            continue
        d = math.atan2(math.sin(tracker.yaw[j] - tracker.yaw[i]), math.cos(tracker.yaw[j] - tracker.yaw[i]))
        kappa = abs(d) / max(1e-3, tracker.s[j] - tracker.s[i])
        if kappa > 1e-3:
            vmin = min(vmin, math.sqrt(lat_acc / kappa))
    return vmin


def main():
    ap = argparse.ArgumentParser(description='녹화 자료 만들기')
    ap.add_argument('--name', required=True)
    ap.add_argument('--weather', choices=['day', 'rain_night'], required=True)
    ap.add_argument('--port', type=int, default=2200)
    ap.add_argument('--start-s', type=float, default=0.0)
    ap.add_argument('--end-s', type=float, default=440.0)
    ap.add_argument('--max-seconds', type=float, default=115.0)
    ap.add_argument('--speed-kmh', type=float, default=30.0)
    ap.add_argument('--out-root', default='data/recordings')
    ap.add_argument('--no-server', action='store_true', help='이미 켜진 서버 사용')
    args = ap.parse_args()

    root = Path.cwd()
    out = root / args.out_root / args.name
    if out.exists():
        raise SystemExit(f'이미 있음: {out}')
    out.mkdir(parents=True)
    log_dir = root / 'runs/world' / f'{args.name}_server'
    route = load_route(root / 'config/route.json')
    scenario = json.loads((root / 'config/scenario.json').read_text())
    lights_cfg = json.loads((root / 'config/traffic_lights.json').read_text())
    sensor_cfg = load_sensor_config(root / 'config/sensors.json')
    preset = scenario['weather_presets']['day' if args.weather == 'day' else 'rain_night']

    proc = None if args.no_server else start_server(args.port, log_dir, headless=True)
    actors, rig, sink, world, original = [], None, None, None, None
    t_wall = time.monotonic()
    try:
        print('CARLA 연결 중...', flush=True)
        if proc is not None:
            wait_server(args.port, proc)
        client = connect(args.port)
        world, original = prepare_world(client)
        parking = clear_parked_map_vehicles(world)
        world.set_weather(weather_from(preset))
        print(f"지도 정적 차량 끔: {parking['disabled_map_vehicles']}개", flush=True)
        road_map = world.get_map()
        tracker = RouteTracker(route['points'])
        tracker.reset_to_s(args.start_s)

        # 자차
        x, y, yaw, raw = tracker.point_at(args.start_s)
        ego = spawn_ego(world, carla_transform_at((x, y, yaw), raw['z']))
        actors.append(ego)
        roles = {}
        wheelbase, max_steer, _ = vehicle_geometry(ego)

        # 소품: 오른쪽 갓길 주차차, 밴, 보행자, 마주 오는 차, 뒤차
        def lw(s):
            return tracker.point_at(s)[3]['lane_width']
        s0 = args.start_s
        parked = spawn_parked_row(world, tracker, s0 + 30, s0 + 42, shoulder_offset(lw(s0 + 35)), gap_m=6.5)
        parked += spawn_parked_row(world, tracker, 282, 300, shoulder_offset(lw(290)), gap_m=6.5, start_index=3)
        van = spawn_vehicle_at(world, tracker, 312, shoulder_offset(lw(312)), VAN_TYPE, 'parked_van')
        if van is not None:
            parked.append(van)
        for a in parked:
            roles[a.id] = 'parked'
        actors += parked
        # 보행자: 밴 앞 오른쪽 보도에서 왼쪽으로 건넘
        ped_s = 318.0
        px, py, pyaw, praw = tracker.point_at(ped_s)
        side = -(praw['lane_width'] / 2 + 1.3)   # 갓길(밴 앞)에서 출발
        wx, wy = px - math.sin(pyaw) * side, py + math.cos(pyaw) * side
        walker = spawn_walker(world, (wx, -wy, praw['z']), math.degrees(-(pyaw + math.pi / 2)))
        if walker is not None:
            roles[walker.id] = 'pedestrian'
            actors.append(walker)
        # 마주 오는 차: 위쪽 직선 반대 차로, 서쪽 끝에서 동쪽으로
        ox, oy, oyaw, oraw = tracker.point_at(352)
        import carla
        opp_xy, opp_wps = lane_path(road_map, carla.Location(x=ox, y=-oy, z=oraw['z']), steps=220, opposite=True)
        oncoming = None
        if opp_wps:
            tf = opp_wps[0].transform
            tf.location.z += 0.4
            bp = world.get_blueprint_library().find('vehicle.audi.a2')
            bp.set_attribute('role_name', 'oncoming')
            oncoming = world.try_spawn_actor(bp, tf)
            if oncoming is not None:
                roles[oncoming.id] = 'oncoming'
                actors.append(oncoming)
        opp_follow = PathFollower(opp_xy, wheelbase=2.6, max_steer_rad=1.2)
        # 뒤차: 경로 끝(출발점 뒤)에서 따라옴
        back_pts = [p for p in route['points'] if p['s'] >= tracker.length - 40] + route['points']
        follower = None
        fx, fy, fyaw = back_pts[0]['x'], back_pts[0]['y'], back_pts[0]['yaw']
        bp = world.get_blueprint_library().find('vehicle.toyota.prius')
        bp.set_attribute('role_name', 'follower')
        follower = world.try_spawn_actor(bp, carla_transform_at((fx, fy, fyaw), back_pts[0]['z']))
        if follower is not None:
            roles[follower.id] = 'follower'
            actors.append(follower)
        f_follow = PathFollower(carla_path_from_map(back_pts), wheelbase=2.7, max_steer_rad=1.2)

        rig = None
        sink = FileSink(out)
        rig = SensorRig(world, ego, sensor_cfg, sink, use_rear=False)
        truth = TruthWriter(world, ego, roles, light_ids=[l['opendrive_id'] for l in lights_cfg['lights']])
        follow = PathFollower(carla_path_from_map(route['points']), wheelbase=wheelbase, max_steer_rad=max_steer)
        follow.i = tracker.index

        odo = (out / 'odometry.jsonl').open('w')
        gt = (out / 'groundtruth.jsonl').open('w')
        tl_by_id = {str(t.get_opendrive_id()): t for t in world.get_actors().filter('traffic.traffic_light')}
        stops = [(l['route_s_stop_line'], tl_by_id.get(l['opendrive_id'])) for l in lights_cfg['lights']]
        v_max = args.speed_kmh / 3.6
        fr = scenario['first_red_light']
        first_line = next(l['stop_line'] for l in lights_cfg['lights'] if l['opendrive_id'] == fr['opendrive_id'])
        red = FirstRedLight(world, fr['opendrive_id'], fr['stop_line_s'], fr['trigger_s'])
        walker_started = False
        oncoming_started = False
        events = []
        start_sim = None
        red_stops = 0
        was_stopped_red = False
        frame = world.tick()
        print(f'녹화 시작: {args.name} ({args.weather})', flush=True)
        while True:
            snap = world.get_snapshot()
            st = snap.find(ego.id)
            tf, vel = st.get_transform(), st.get_velocity()
            speed = math.hypot(vel.x, vel.y)
            sim = snap.timestamp.elapsed_seconds
            if start_sim is None:
                start_sim = sim
            mx, my, myaw = tf.location.x, -tf.location.y, yaw_to_map(tf.rotation.yaw)
            s, cte = tracker.locate(mx, my)
            # 기록: odometry
            (_, _, _), q = pose_to_map(tf.location.x, tf.location.y, tf.location.z,
                                        tf.rotation.roll, tf.rotation.pitch, tf.rotation.yaw)
            bvx, bvy, bvz = velocity_to_base(vel.x, vel.y, vel.z, myaw)
            wz = angular_z_to_ros(st.get_angular_velocity().z)
            odo.write(json.dumps({'stamp': round(sim, 4), 'frame': snap.frame, 'x': round(mx, 3), 'y': round(my, 3),
                                  'z': round(tf.location.z, 3), 'yaw': round(myaw, 5),
                                  'q': [round(v, 6) for v in q],
                                  'vx': round(bvx, 4), 'vy': round(bvy, 4), 'vz': round(bvz, 4),
                                  'wz': round(wz, 5), 'route_s': round(s, 2), 'cross_track': round(cte, 3)}) + '\n')
            gt.write(json.dumps(truth.collect(snap, st)) + '\n')
            if s >= args.end_s or sim - start_sim >= args.max_seconds:
                break
            gap = bumper_gap(dict(x=mx, y=my, yaw=myaw), first_line)
            for e in red.update(sim, s, speed, gap):
                events.append(dict(e, stamp=round(sim, 3)))
                print('  신호:', e['event'], flush=True)
            # 속도 정하기 (녹화 전용: 정답 신호·보행자 사용)
            target = min(v_max, curvature_speed(tracker, s, v_max))
            for stop_s, tl in stops:
                if tl is None:
                    continue
                d = stop_s - s - 2.6   # 앞범퍼 기준
                if -1.0 < d < 45 and str(tl.get_state()) in ('Red', 'Yellow'):
                    if not (str(tl.get_state()) == 'Yellow' and d < speed * 1.0):
                        target = min(target, max(0.0, math.sqrt(max(0.0, 2 * 2.0 * (d - 1.0)))))
                        if d < 1.5:
                            target = 0.0
            if target == 0.0 and speed < 0.2 and not was_stopped_red:
                red_stops += 1
                was_stopped_red = True
                events.append({'stamp': round(sim, 3), 'event': 'red_light_stop', 'route_s': round(s, 1)})
            if target > 0.5:
                was_stopped_red = False
            if walker is not None:
                ws = snap.find(walker.id)
                if ws is not None:
                    wl = ws.get_transform().location
                    rel_x = math.cos(myaw) * (wl.x - mx) + math.sin(myaw) * (-wl.y - my)
                    rel_y = -math.sin(myaw) * (wl.x - mx) + math.cos(myaw) * (-wl.y - my)
                    if 0 < rel_x < 25 and abs(rel_y) < 2.6:
                        target = 0.0 if rel_x < 14 else min(target, 2.0)
            # 보행자 출발
            if walker is not None and not walker_started and s >= ped_s - 32:
                d = carla.Vector3D(x=-math.sin(pyaw) * 1.0, y=-math.cos(pyaw) * 1.0, z=0.0)
                walker.apply_control(carla.WalkerControl(direction=d, speed=1.6))
                walker_started = sim
                events.append({'stamp': round(sim, 3), 'event': 'pedestrian_start', 'route_s': round(s, 1)})
            if walker is not None and walker_started and sim - walker_started > 9.0:
                walker.apply_control(carla.WalkerControl(speed=0.0))
            # 마주 오는 차 출발
            if oncoming is not None and not oncoming_started and s >= 262:
                oncoming_started = sim
                events.append({'stamp': round(sim, 3), 'event': 'oncoming_start', 'route_s': round(s, 1)})
            if oncoming is not None and oncoming_started:
                os_ = snap.find(oncoming.id)
                otf, ov = os_.get_transform(), os_.get_velocity()
                osp = math.hypot(ov.x, ov.y)
                otarget = 7.0 if opp_follow.remaining() > 5 else 0.0
                if walker is not None:
                    wl = snap.find(walker.id).get_transform().location
                    oyw = math.radians(otf.rotation.yaw)
                    dx, dy = wl.x - otf.location.x, wl.y - otf.location.y
                    ax_, lat_ = math.cos(oyw) * dx + math.sin(oyw) * dy, -math.sin(oyw) * dx + math.cos(oyw) * dy
                    if 0 < ax_ < 15 and abs(lat_) < 2.5:
                        otarget = 0.0
                th, br = opp_follow.pedals(otarget, osp)
                oncoming.apply_control(carla.VehicleControl(
                    throttle=th, brake=br, steer=opp_follow.steer(otf.location.x, otf.location.y, otf.rotation.yaw, osp)))
            if follower is not None:
                fs = snap.find(follower.id)
                ftf, fv = fs.get_transform(), fs.get_velocity()
                fsp = math.hypot(fv.x, fv.y)
                gap = math.hypot(ftf.location.x - tf.location.x, ftf.location.y - tf.location.y)
                ftarget = max(0.0, min(10.0, speed + 0.3 * (gap - 40.0)))
                if gap < 15:
                    ftarget = 0.0
                th, br = f_follow.pedals(ftarget, fsp)
                follower.apply_control(carla.VehicleControl(
                    throttle=th, brake=br, steer=f_follow.steer(ftf.location.x, ftf.location.y, ftf.rotation.yaw, fsp)))
            th, br = follow.pedals(target, speed)
            steer = follow.steer(tf.location.x, tf.location.y, tf.rotation.yaw, speed)
            lights = carla.VehicleLightState.Position
            if args.weather == 'rain_night':
                lights |= carla.VehicleLightState.LowBeam
            if br > 0:
                lights |= carla.VehicleLightState.Brake
            ego.set_light_state(carla.VehicleLightState(lights))
            ego.apply_control(carla.VehicleControl(throttle=th, brake=br, steer=steer))
            frame = world.tick()
            # 라이다가 이 틱을 처리할 때까지 잠깐 기다림 (자료 빠짐 방지)
            wait_end = time.monotonic() + 2.0
            while sink.last_lidar_frame < frame and time.monotonic() < wait_end:
                time.sleep(0.002)
            if snap.frame % 100 == 0:
                print(f'  {sim - start_sim:5.1f}s  s={s:6.1f}m  {speed * 3.6:4.1f}km/h', flush=True)
        odo.close()
        gt.close()
        status = rig.status()
        rig.destroy()
        rig = None
        sink.close()
        # 메타 정보
        fc = sensor_cfg['front_camera']
        meta = {
            'name': args.name, 'map': route['map'], 'server_map': road_map.name,
            'created': datetime.now().isoformat(timespec='seconds'),
            'weather': args.weather, 'weather_parameters': preset,
            'sensors': sensor_cfg, 'front_camera_K': camera_matrix(fc),
            'route_file': 'config/route.json', 'route_s_range': [args.start_s, round(s, 1)],
            'duration_sim_s': round(sim - start_sim, 2),
            'ego_driving': '녹화 전용 단순 경로 추종(pure pursuit). CARLA 정답 위치 사용, 신호·보행자 정지도 정답값 사용. 자료 수집용이며 자율주행 결과가 아님.',
            'props': {'parked': len(parked), 'van_s': 312, 'pedestrian_cross_s': ped_s,
                      'oncoming': oncoming is not None, 'follower': follower is not None},
            **parking,
            'counts': sink.counts, 'sensor_status': status,
            'lidar_points_mean': round(float(np.mean(sink.lidar_points)), 1) if sink.lidar_points else 0,
            'red_light_stops': red_stops, 'events': events,
            'formats': {
                'front.jsonl': 'stamp(시뮬레이션 s), frame, file(PNG bgr 960x540)',
                'lidar.jsonl': 'stamp, frame, file(.npy Nx4 float32 base_link x,y,z,intensity), points',
                'imu.jsonl': 'stamp, frame, accel[3] m/s2(중력 포함), gyro[3] rad/s, base_link ROS 부호',
                'odometry.jsonl': 'stamp, frame, x,y,z,yaw (map), q(x,y,z,w), vx,vy,vz (base_link), wz(rad/s, 왼쪽 +), route_s, cross_track(왼쪽 +)',
                'groundtruth.jsonl': '평가 전용. actors[id, role, class, type, size_m(l,w,h), x,y,z,yaw (map), vx,vy (map), base_x, base_y], traffic_lights[opendrive_id, state]',
            },
            'wall_seconds': round(time.monotonic() - t_wall, 1),
        }
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n')
        print(f'녹화 끝: {out}  {meta["duration_sim_s"]}s, 영상 {sink.counts["front"]}장, 라이다 {sink.counts["lidar"]}장, 빨간불 정지 {red_stops}번', flush=True)
    finally:
        try:
            red.release()
        except Exception:
            pass
        if rig is not None:
            rig.destroy()
        destroy_actors(actors)
        if world is not None and original is not None:
            try:
                world.apply_settings(original)
            except RuntimeError:
                pass
        stop_process(proc)
        print('CARLA 종료', flush=True)


if __name__ == '__main__':
    main()
