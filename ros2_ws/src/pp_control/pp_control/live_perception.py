"""Live RGB input for the unmodified teammate detector; stationary camera test."""
import argparse
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import sys
import threading
import time

import cv2
import numpy as np

TITLE = 'PBB2 | Live camera lane review'


class WindowCloseCheck:
    """GTK 4.5.x does not support WND_PROP_VISIBLE: -1 is not a close event.

    AUTOSIZE is supported by GTK and returns 0 for our normal resizable window.
    Arm only after observing a supported value, then detect its disappearance.
    """
    def __init__(self, title):
        self.title = title
        self.seen_open = False
        self.last_value = None

    def closed(self):
        try:
            value = cv2.getWindowProperty(self.title, cv2.WND_PROP_AUTOSIZE)
        except cv2.error:
            self.last_value = None
            return self.seen_open
        self.last_value = float(value) if math.isfinite(value) else None
        if self.last_value is not None and self.last_value >= 0:
            self.seen_open = True
            return False
        return self.seen_open


class LatestFrame:
    """One retained frame: a slow display must not build a stale-image backlog."""
    def __init__(self):
        self.condition = threading.Condition()
        self.item = None
        self.received = self.replaced = 0

    def put(self, image):
        with self.condition:
            self.received += 1
            self.replaced += int(self.item is not None)
            self.item = (image, time.monotonic())
            self.condition.notify()

    def get(self, timeout=0.05):
        with self.condition:
            if not self.condition.wait_for(lambda: self.item is not None, timeout):
                raise queue.Empty
            item, self.item = self.item, None
            return item


def load_detector(project):
    path = project / 'PBB2_OpenCV_lane_prototype/lane_viewer.py'
    spec = importlib.util.spec_from_file_location('pp_teammate_lane_viewer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PaintDetector()


def load_config(path):
    config = json.loads(path.read_text())
    keys = {'width', 'height', 'fov_deg', 'fps', 'x_m', 'z_m', 'pitch_deg'}
    if set(config) != keys or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                 or not math.isfinite(v) for v in config.values()):
        raise ValueError('camera_front.json의 카메라 설정을 확인하세요.')
    if (not isinstance(config['width'], int) or not isinstance(config['height'], int)
            or config['width'] != 960 or config['height'] != 540
            or not 50 <= config['fov_deg'] <= 120 or not 1 <= config['fps'] <= 20
            or not 0 <= config['x_m'] <= 3 or not 1 <= config['z_m'] <= 3
            or not -20 <= config['pitch_deg'] <= 10):
        raise ValueError('검출 기준 해상도 960x540 및 카메라 화각/주기/위치를 확인하세요.')
    return config


def bgr_image(image):
    if (image.width, image.height) != (960, 540):
        raise ValueError(f'예상하지 못한 카메라 크기: {image.width}x{image.height}')
    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
    if raw.size != image.width * image.height * 4:
        raise ValueError('CARLA BGRA 데이터 길이가 맞지 않습니다.')
    # CARLA delivers BGRA, while PaintDetector expects BGR. Own the buffer.
    return raw.reshape(image.height, image.width, 4)[:, :, :3].copy()


def process_image(detector, image, received_at):
    bgr = bgr_image(image)
    started = time.monotonic()
    overlay, groups, _ = detector.render(bgr)
    finished = time.monotonic()
    record = {
        'frame': int(image.frame), 'sensor_timestamp_sim_s': float(image.timestamp),
        'source': 'camera', 'coordinate_system': 'image_pixels_x_right_y_down',
        'width': image.width, 'height': image.height,
        'left_segments_px': [points.tolist() for points in groups[0]],
        'right_segments_px': [points.tolist() for points in groups[1]],
        'detector_ms': (finished - started) * 1000,
        'receive_to_result_ms': (finished - received_at) * 1000,
    }
    return bgr, overlay, record


def display_frame(bgr, overlay, record, stale=False):
    canvas = np.zeros((600, 1920, 3), np.uint8)
    canvas[40:580, :960] = bgr
    canvas[40:580, 960:] = overlay
    cv2.putText(canvas, 'LIVE RGB | PARKED', (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 2)
    cv2.putText(canvas, 'OPENCV LANE SEGMENTS', (976, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (70, 240, 120), 2)
    text = (f'Frame {record["frame"]} | sim {record["sensor_timestamp_sim_s"]:.2f}s | '
            f'detector {record["detector_ms"]:.1f}ms | '
            f'L/R segments {len(record["left_segments_px"])}/{len(record["right_segments_px"])} | Q: quit')
    cv2.putText(canvas, text, (16, 598), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1)
    if stale:
        canvas[40:580] //= 3
        cv2.putText(canvas, 'STALE CAMERA - WAITING FOR A NEW FRAME', (180, 290),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 40, 255), 3)
    return canvas


class LiveScene:
    """Own only this viewer's vehicle/sensor and restore its visual changes."""
    def __init__(self, world, carla):
        self.world, self.carla = world, carla
        self.vehicle = self.sensor = None
        self.weather = self.spectator_pose = None

    def start(self, config, weather, spawn_index, frames):
        world, carla = self.world, self.carla
        settings = world.get_settings()
        if settings.synchronous_mode or settings.no_rendering_mode:
            raise RuntimeError('비동기·렌더링 활성화 맵이 필요합니다. run_map_only.sh의 READY 이후 실행하세요.')
        actors = world.get_actors()
        if any(actors.filter(pattern) for pattern in ('vehicle.*', 'sensor.*', 'walker.*')):
            raise RuntimeError('차량/센서/보행자가 이미 있습니다. 기존 실행을 종료하고 빈 맵에서 시작하세요.')
        road_map = world.get_map()
        if road_map.name.split('/')[-1] not in ('Town10HD', 'Town10HD_Opt'):
            raise RuntimeError('Town10HD 맵이 필요합니다. 이 프로그램은 기존 맵을 교체하지 않습니다.')
        if spawn_index is None:
            # Same starting location as the dataset, used only for placement.
            waypoint = road_map.get_waypoint_xodr(18, -1, 5.0)
            if waypoint is None:
                raise RuntimeError('기준 생성 위치가 없습니다. --spawn-index로 생성 위치를 지정하세요.')
            origin = waypoint.transform
            transform = carla.Transform(carla.Location(x=origin.location.x, y=origin.location.y,
                                                       z=origin.location.z + .6), origin.rotation)
        else:
            positions = road_map.get_spawn_points()
            if not 0 <= spawn_index < len(positions):
                raise ValueError(f'--spawn-index 범위: 0..{len(positions)-1}')
            transform = positions[spawn_index]
        library = world.get_blueprint_library()
        blueprint = library.find('vehicle.lincoln.mkz_2020')
        blueprint.set_attribute('role_name', 'pp_live_perception')
        self.vehicle = world.try_spawn_actor(blueprint, transform)
        if self.vehicle is None:
            raise RuntimeError('해당 위치에 차량을 생성할 수 없습니다. --spawn-index 20 등 다른 위치를 사용하세요.')
        self.vehicle.set_autopilot(False)
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam | carla.VehicleLightState.Brake
        self.vehicle.set_light_state(carla.VehicleLightState(lights))
        self.weather = world.get_weather()
        selected = carla.WeatherParameters.ClearNoon if weather == 'day' else carla.WeatherParameters(
            cloudiness=80., precipitation=60., precipitation_deposits=40., wetness=80.,
            wind_intensity=20., sun_altitude_angle=-15., sun_azimuth_angle=0., fog_density=0.)
        world.set_weather(selected)
        # Camera geometry and low beams match the recording setup.
        blueprint = library.find('sensor.camera.rgb')
        for key, value in {'image_size_x': config['width'], 'image_size_y': config['height'],
                           'fov': config['fov_deg'], 'sensor_tick': 1 / config['fps'],
                           'lens_k': 0., 'lens_kcube': 0.}.items():
            blueprint.set_attribute(key, str(value))
        mount = carla.Transform(carla.Location(x=config['x_m'], z=config['z_m']),
                                carla.Rotation(pitch=config['pitch_deg']))
        self.sensor = world.spawn_actor(blueprint, mount, attach_to=self.vehicle,
                                       attachment_type=carla.AttachmentType.Rigid)
        self.sensor.listen(frames.put)
        spectator = world.get_spectator()
        self.spectator_pose = spectator.get_transform()
        yaw = math.radians(transform.rotation.yaw)
        spectator.set_transform(carla.Transform(carla.Location(
            x=transform.location.x - 7 * math.cos(yaw),
            y=transform.location.y - 7 * math.sin(yaw), z=transform.location.z + 4),
            carla.Rotation(pitch=-18., yaw=transform.rotation.yaw)))

    def close(self):
        errors = []

        def attempt(name, action):
            try:
                if action() is False:
                    errors.append(name + ': CARLA returned False')
            except Exception as exc:
                errors.append(name + ': ' + str(exc))

        if self.sensor is not None:
            attempt('sensor.stop', self.sensor.stop)
            attempt('sensor.destroy', self.sensor.destroy)
            self.sensor = None
        if self.vehicle is not None:
            attempt('vehicle.destroy', self.vehicle.destroy)
            self.vehicle = None
        if self.weather is not None:
            attempt('weather.restore', lambda: self.world.set_weather(self.weather))
            self.weather = None
        if self.spectator_pose is not None:
            attempt('spectator.restore', lambda: self.world.get_spectator().set_transform(self.spectator_pose))
            self.spectator_pose = None
        return errors


def main():
    parser = argparse.ArgumentParser(description='정차 차량의 실시간 CARLA 카메라 → 원본 OpenCV 차선 검출')
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--weather', choices=('day', 'rain_night'), default='rain_night',
                        help='기본: rain_night(우천·야간), 비교용 주간: day')
    parser.add_argument('--spawn-index', type=int, help='생략하면 기존 촬영 시작 위치')
    parser.add_argument('--headless', action='store_true', help='창 없이 검출 기록만 남기기')
    parser.add_argument('--duration', type=float, default=0., help='첫 영상 이후 실행 시간(초), 0이면 종료 입력까지')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65533 or not math.isfinite(args.duration) or args.duration < 0:
        parser.error('port는 1024..65533, duration은 0 이상의 유한한 초 값이어야 합니다.')
    project = args.project_dir.resolve()
    output = project / 'runs' / ('live_perception_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    frames, scene, log, window_check = LatestFrame(), None, None, None
    run_started = time.monotonic()
    result = {'status': 'ERROR', 'port': args.port, 'weather': args.weather,
              'processed_frames': 0, 'mode': 'stationary_live_camera_review',
              'autonomous_driving_verified': False, 'perception_topic_published': False,
              'headless': args.headless, 'duration_s': args.duration, 'exit_reason': None}

    def interrupted(signum, frame):
        result['exit_reason'] = signal.Signals(signum).name
        raise KeyboardInterrupt

    old_sigterm = signal.signal(signal.SIGTERM, interrupted)
    try:
        if not args.headless:
            if not any(os.environ.get(k) for k in ('DISPLAY', 'WAYLAND_DISPLAY')):
                raise RuntimeError('바탕화면 터미널에서 실행하세요. 화면 없이 검사는 --headless --duration 10을 사용하세요.')
            if re.search(r'GUI:\s+NONE', cv2.getBuildInformation()):
                raise RuntimeError('현재 OpenCV가 GUI를 지원하지 않습니다.')
        config = load_config(project / 'camera_front.json')
        detector = load_detector(project)
        cv2.setNumThreads(1)
        import carla
        # Avoid constructing a permanently failed rpclib connection before TCP is ready.
        with socket.create_connection(('127.0.0.1', args.port), timeout=3.):
            pass
        client = carla.Client('127.0.0.1', args.port, 1)
        client.set_timeout(10.)
        version = client.get_server_version()
        if version != client.get_client_version():
            raise RuntimeError(f'CARLA 버전 불일치: 서버={version}, Python={client.get_client_version()}')
        world = client.get_world()
        result.update(server_version=version, map=world.get_map().name, camera=config,
                      opencv=cv2.__version__, numpy=np.__version__)
        scene = LiveScene(world, carla)
        scene.start(config, args.weather, args.spawn_index, frames)
        log = (output / 'detections.jsonl').open('x', buffering=1)
        if not args.headless:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TITLE, 1440, 450)
            waiting = np.zeros((600, 1920, 3), np.uint8)
            cv2.putText(waiting, 'WAITING FOR LIVE CAMERA | Q: quit', (120, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (230, 230, 230), 2)
            cv2.imshow(TITLE, waiting)
            window_check = WindowCloseCheck(TITLE)
            window_check.closed()  # Observe the created window before processing close events.
        weather_label = '우천·야간' if args.weather == 'rain_night' else '맑은 주간'
        print(f'환경: {weather_label}. 차량은 정차 상태입니다.\n'
              f'카메라 첫 영상을 기다립니다. 로그: {output}', flush=True)
        started, first_at, last_received = time.monotonic(), None, None
        last_result, last_report = None, started
        while True:
            try:
                image, received = frames.get()
            except queue.Empty:
                pass
            else:
                bgr, overlay, record = process_image(detector, image, received)
                log.write(json.dumps(record) + '\n')
                result['processed_frames'] += 1
                last_received, last_result = received, (bgr, overlay, record)
                if first_at is None:
                    first_at = time.monotonic()
                    result.update(status='STREAMING', first_frame=record['frame'])
                    (output / 'ready.json').write_text(json.dumps(result, indent=2) + '\n')
                    print('LIVE READY: 실시간 원본/검출 화면. Q 또는 Esc로 종료합니다.', flush=True)
            now = time.monotonic()
            if first_at is None and now - started > 20:
                raise TimeoutError('20초 동안 카메라 영상이 오지 않았습니다. CARLA 렌더링과 동기 모드를 확인하세요.')
            if last_received is not None and now - last_received > 3:
                raise TimeoutError('3초 동안 새 카메라 영상이 없습니다. 이번 연결을 종료합니다.')
            if not args.headless:
                if last_result is not None:
                    cv2.imshow(TITLE, display_frame(*last_result, stale=now - last_received > 1))
                if cv2.waitKey(10) & 0xFF in (27, ord('q'), ord('Q')):
                    result['exit_reason'] = 'quit_key'
                    break
                if window_check.closed():
                    result['exit_reason'] = 'window_closed'
                    break
            if now - last_report > 5:
                print(f'처리 {result["processed_frames"]}장 / 최신 영상 우선으로 건너뜀 {frames.replaced}장', flush=True)
                last_report = now
            if first_at is not None and args.duration and now - first_at >= args.duration:
                result['exit_reason'] = 'duration_elapsed'
                break
        result['status'] = 'CLOSED'
        return 0
    except KeyboardInterrupt:
        result['status'] = 'STOPPED'
        result['exit_reason'] = result['exit_reason'] or 'SIGINT'
        return 0
    except Exception as exc:
        result.update(status='ERROR', error=str(exc), exit_reason='error')
        print(f'실행 실패: {exc}\n맵 실행 터미널의 READY와 포트 {args.port}를 확인하세요.\n로그: {output}',
              file=sys.stderr, flush=True)
        return 1
    finally:
        old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            errors = scene.close() if scene is not None else []
            if log is not None:
                log.close()
            if not args.headless:
                cv2.destroyAllWindows()
            result.update(received_frames=frames.received, skipped_pending_frames=frames.replaced,
                          cleanup_errors=errors, elapsed_wall_s=time.monotonic() - run_started,
                          window_autosize_last=window_check.last_value if window_check else None)
            (output / 'session.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
            if errors:
                print('정리 중 확인 필요: ' + '; '.join(errors), file=sys.stderr)
            reason = {'quit_key': 'Q/Esc 입력', 'window_closed': '인지 창 닫기',
                      'duration_elapsed': '지정한 실행 시간 완료', 'SIGINT': 'Ctrl+C',
                      'SIGTERM': '종료 신호', 'error': result.get('error', '오류')}.get(
                          result['exit_reason'], result['exit_reason'])
            print(f'인지 시험 종료 사유: {reason}. 처리 {result["processed_frames"]}장.\n'
                  f'맵 서버는 별도로 유지됩니다. 기록: {output}', flush=True)
        finally:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)


if __name__ == '__main__':
    raise SystemExit(main())
