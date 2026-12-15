"""Own a dedicated CARLA server and collect evidence for a short control test."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time

from .startup import wait_for_server
from .speed_trial import LIMIT_MPS, evaluate_speed_trial
from .town_route import evaluate_town_route, validate_corner_speed
from .planning_trial import evaluate_planning_trial
from .lateral import validate_steering_limit


def record_gpu_status(output, label):
    """Read-only GPU status, including processes; keep evidence next to CARLA logs."""
    try:
        status = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
        detail = status.stdout + status.stderr
        healthy = status.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        detail, healthy = str(exc), False
    with (output / 'gpu_status.log').open('a') as stream:
        stream.write(f'\n[{datetime.now().isoformat(timespec="seconds")}] {label}\n{detail}\n')
    return healthy


def read_rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return [row for row in csv.DictReader(stream) if row.get('collisions') is not None]


def read_plans(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A writer may not have finished its last line yet.
    return records


def evaluate(rows):
    groups = {name: [r for r in rows if r['phase'] == name] for name in
              ('DRIVE', 'BRAKE', 'DRIVE_AGAIN', 'PLANNING_DROPOUT')}
    checks = {}
    for phase in ('DRIVE', 'DRIVE_AGAIN'):
        checks[phase.lower()] = any(float(r['speed_mps']) > 1.0 for r in groups[phase])
    for phase in ('BRAKE', 'PLANNING_DROPOUT'):
        data = groups[phase]
        # Require a full second of stopped samples, not one near-zero frame.
        tail = [r for r in data if float(r['sim_time']) >= float(data[-1]['sim_time'])-1] if data else []
        checks[phase.lower() + '_stopped'] = bool(tail) and (
            float(tail[-1]['sim_time'])-float(tail[0]['sim_time']) >= 0.9
            and max(float(r['speed_mps']) for r in tail) < 0.2)
    checks['dropout_detected_by_controller'] = any(
        r['reason'] in ('planning_expired', 'planning_wall_timeout')
        and float(r['throttle']) == 0 and float(r['brake']) >= 0.99
        for r in groups['PLANNING_DROPOUT'])
    checks['no_collision'] = bool(rows) and max(int(r['collisions']) for r in rows) == 0
    checks['speed_within_limit'] = bool(rows) and max(float(r['speed_mps']) for r in rows) <= 3.5
    checks['vehicle_moved'] = bool(rows) and max(float(r['distance_m']) for r in rows) > 2.0
    checks['no_bridge_guard_triggered'] = not any(r['reason'] in (
        'collision_latched', 'demo_speed_limit', 'demo_distance_limit') for r in rows)
    return checks


class Session:
    def __init__(self, output, environment):
        self.output, self.environment = output, environment
        self.processes = []
        self.streams = []

    def start(self, name, arguments, cwd=None):
        stream = (self.output / (name + '.log')).open('w')
        self.streams.append(stream)
        process = subprocess.Popen(arguments, cwd=cwd, env=self.environment,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        self.processes.append((name, process))
        return process

    def check(self):
        for name, process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(f'{name} exited with {process.returncode}; see {name}.log')

    def close(self):
        # Planner/controller first, then bridge destroys its own actors and restores
        # settings, then the server. Never signal processes this runner did not start.
        for _, process in reversed(self.processes):
            if process.poll() is not None:
                continue
            for sig, timeout in ((signal.SIGINT, 6), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(process.pid, sig)
                    process.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break
        for stream in self.streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description='CARLA speed and stop commissioning')
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--carla-root', type=Path, default=Path('/home/leey00jae/CARLA'))
    parser.add_argument('--port', type=int, default=2100)
    parser.add_argument('--domain-id', type=int, default=42)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--profile', choices=('speed60', 'low_speed', 'town_route', 'planning_commands', 'camera_capture'), default='speed60',
                        help='Straight-road speed test, low-speed stop test, or Town10HD curve tracking')
    parser.add_argument('--external-planner', action='store_true',
                        help='With planning_commands: start CARLA/control only, wait for a separate /planning publisher')
    parser.add_argument('--gpu', choices=('nvidia', 'auto'), default='nvidia',
                        help='NVIDIA offload for this laptop; auto leaves GPU selection to the system')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--weather', choices=('day', 'rain_night'), default='day', help='Camera capture environment')
    parser.add_argument('--camera-config', type=Path, help='Camera JSON settings for camera_capture')
    parser.add_argument('--corner-speed-kmh', type=float, default=0.0,
                        help='Corner cap up to 60; paired with --steering-limit-deg becomes a fixed target experiment')
    parser.add_argument('--steering-limit-deg', type=float, default=0.0,
                        help='Simulation experiment: wheel-angle limit 1..15 deg, paired with a positive --corner-speed-kmh; 0 keeps baseline')
    args = parser.parse_args()
    try:
        validate_corner_speed(args.corner_speed_kmh)
        validate_steering_limit(args.steering_limit_deg)
    except ValueError as exc:
        parser.error(str(exc))
    if args.corner_speed_kmh and args.profile not in ('town_route', 'camera_capture'):
        parser.error('--corner-speed-kmh requires --profile town_route or camera_capture')
    if args.steering_limit_deg and not args.corner_speed_kmh:
        parser.error('--steering-limit-deg requires a positive --corner-speed-kmh')
    steering_experiment = bool(args.steering_limit_deg)
    if args.external_planner and args.profile != 'planning_commands':
        parser.error('--external-planner requires --profile planning_commands')
    if not 1024 <= args.port <= 65533 or not 0 <= args.domain_id <= 101 or args.timeout <= 0:
        parser.error('Use port 1024..65533, domain ID 0..101 and a positive timeout')
    capture = args.profile == 'camera_capture'
    if capture:
        from .camera_data import CameraConfig
        args.camera_config = (args.camera_config or args.project_dir/'camera_front.json').resolve()
        try:
            CameraConfig.load(args.camera_config)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f'Camera configuration: {exc}')
    prefix = f'capture_{args.weather}_' if capture else 'control_'
    output = args.project_dir.resolve() / 'runs' / (prefix + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(ROS_DOMAIN_ID=str(args.domain_id), ROS_LOCALHOST_ONLY='1',
                       ROS_LOG_DIR=str(output / 'ros_logs'), PYTHONUNBUFFERED='1')
    session = Session(output, environment)
    result = {'status': 'ERROR', 'test': 'CARLA control commissioning',
              'inputs': 'MOCK planning and simulator-ground-truth odometry',
              'port': args.port, 'ros_domain_id': args.domain_id,
              'gpu_selection_requested': args.gpu,
              'profile': args.profile,
              'corner_speed_kmh': args.corner_speed_kmh,
              'speed_policy': ('fixed_corner_with_steering_experiment' if steering_experiment else
                               'curvature_based_with_corner_cap' if args.corner_speed_kmh else 'default'),
              'steering_limit_deg': args.steering_limit_deg,
              'planner_source': 'external' if args.external_planner else 'scripted_mock',
              'carla_driving_verified': False}
    if capture:
        result.update(test='S1 front-camera dataset acquisition', capture_weather=args.weather,
            scenario_s1_verified=False, dataset_integrity_verified=False,
            inputs='CARLA RGB sensor; vehicle uses map route and simulator-ground-truth odometry')
    if args.external_planner:
        result['inputs'] = 'External /planning publisher and simulator-ground-truth odometry'
    print(f'Logs: {output}', flush=True)
    if steering_experiment:
        result['corner_speed_semantics'] = 'fixed_corner_steering_experiment'
        result['grading_note'] = ('Steering experiment; original baseline route checks remain, including '
            'curve v²κ <= 3 m/s². See individual checks and camera integrity separately.')
        print(f'EXPERIMENT: straight target 60 km/h; corner target {args.corner_speed_kmh:g} km/h; '
              f'wheel-angle limit {args.steering_limit_deg:g} deg. Vehicle tyre physics unchanged.', flush=True)
    elif args.corner_speed_kmh:
        result['corner_speed_semantics'] = 'additional_cap_with_curvature_limit'
        print(f'Corner speed cap: {args.corner_speed_kmh:g} km/h; straight target: 60 km/h. '
              'Actual corner targets are reduced by curvature; this does not force the cap speed.', flush=True)
    stage = 'preflight'
    try:
        if capture and shutil.disk_usage(output).free < 2*1024**3:
            raise RuntimeError('Camera capture requires at least 2 GiB free disk space')
        # This demo owns its server. A busy port is not permission to reset it.
        for port in (args.port, args.port+1, args.port+2):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(('127.0.0.1', port))
        if args.gpu == 'nvidia':
            stage = 'gpu_preflight'
            if not record_gpu_status(output, 'Before CARLA launch'):
                raise RuntimeError('nvidia-smi failed; inspect gpu_status.log and run nvidia-smi in a desktop terminal')
            nvidia_icd = Path('/usr/share/vulkan/icd.d/nvidia_icd.json')
            if not nvidia_icd.is_file():
                raise FileNotFoundError(f'NVIDIA Vulkan driver manifest not found: {nvidia_icd}')
            # Apply only to processes in this session, not the desktop GPU mode.
            environment.update(__NV_PRIME_RENDER_OFFLOAD='1',
                __VK_LAYER_NV_optimus='NVIDIA_only', __GLX_VENDOR_LIBRARY_NAME='nvidia',
                VK_ICD_FILENAMES=str(nvidia_icd), VK_DRIVER_FILES=str(nvidia_icd))
            print('GPU: NVIDIA render offload requested; status saved to gpu_status.log', flush=True)
        binary = args.carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
        if not binary.is_file():
            raise FileNotFoundError(binary)
        stage = 'server_start'
        command = [str(binary), 'CarlaUE4', '-carla-rpc-port=' + str(args.port),
                   '-quality-level=Low', '-windowed', '-ResX=960', '-ResY=540',
                   '-nosound', '-log', '-stdout', '-FullStdOutLogOutput',
                   '-abslog=' + str(output / 'carla_engine.log')]
        if args.headless:
            command.append('-RenderOffScreen')
        if args.gpu == 'nvidia':
            command.append('-graphicsadapter=0')
        (output / 'launch.json').write_text(json.dumps({
            'command': command,
            'graphics_environment': {key: environment[key] for key in (
                '__NV_PRIME_RENDER_OFFLOAD', '__VK_LAYER_NV_optimus', '__GLX_VENDOR_LIBRARY_NAME',
                'VK_ICD_FILENAMES', 'VK_DRIVER_FILES') if key in environment},
        }, indent=2) + '\n')
        session.start('carla', command, cwd=args.carla_root)
        import carla
        progress = (lambda: record_gpu_status(output, 'Waiting for CARLA RPC')) if args.gpu == 'nvidia' else None
        version = wait_for_server(carla.Client, session.check, '127.0.0.1',
                                  args.port, args.timeout, output, progress)
        print('CARLA connected: ' + version, flush=True)
        if args.gpu == 'nvidia':
            record_gpu_status(output, 'CARLA RPC connected')
        stage = 'bridge_start'
        bridge_command = [sys.executable, '-m', 'pp_control.bridge', '--ros-args',
                      '-p', 'port:=' + str(args.port), '-p', 'reload_map:=true',
                      '-p', 'profile:=' + args.profile,
                      '-p', 'corner_speed_kmh:=' + str(args.corner_speed_kmh),
                      '-p', 'fixed_corner_speed:=' + str(steering_experiment).lower(),
                      '-p', 'steering_limit_deg:=' + str(args.steering_limit_deg),
                      '-p', 'output_dir:=' + str(output)]
        if capture:
            bridge_command += ['-p', 'camera_config:=' + str(args.camera_config),
                               '-p', 'capture_weather:=' + args.weather]
        session.start('bridge', bridge_command)
        deadline = time.monotonic() + args.timeout
        ready = output / 'ready.json'
        while not ready.exists():
            session.check()
            if time.monotonic() > deadline:
                raise TimeoutError('Bridge initialization timed out; see bridge.log')
            time.sleep(0.2)
        geometry = json.loads(ready.read_text())
        result['setup'] = geometry
        stage = 'driving_test'
        controller_command = [sys.executable, '-m', 'pp_control.controller', '--ros-args',
                      '-p', 'steering_limit_deg:=' + str(args.steering_limit_deg),
                      '-p', 'wheelbase_m:=' + str(geometry['wheelbase_m']),
                      '-p', 'max_steer_angle_rad:=' + str(geometry['max_steer_angle_rad'])]
        if args.profile in ('speed60', 'town_route', 'planning_commands', 'camera_capture'):
            controller_command += ['-p', 'max_speed_mps:=' + str(LIMIT_MPS),
                                   '-p', 'max_throttle:=0.8', '-p', 'use_pi:=true']
        if args.profile in ('town_route', 'planning_commands', 'camera_capture'):
            controller_command += ['-p', 'town_tracking:=true', '-p',
                "steering_curve_json:='" + json.dumps(geometry['steering_curve_kmh']) + "'"]
        session.start('controller', controller_command)
        if not args.external_planner:
            module = 'pp_control.team_planner' if args.profile == 'planning_commands' else 'pp_control.demo_planner'
            planner_command = [sys.executable, '-m', module,
                               '--ros-args', '-p', 'profile:=' + args.profile]
            if args.profile in ('town_route', 'camera_capture'):
                planner_command += ['-p', 'corner_speed_kmh:=' + str(args.corner_speed_kmh)]
                planner_command += ['-p', 'fixed_corner_speed:=' + str(steering_experiment).lower()]
            session.start('planner', planner_command)
        messages = {'speed60': '60 km/h -> hold for 5 s -> planning dropout -> stop.',
                    'low_speed': 'low-speed drive -> brake -> drive -> planning dropout.',
                    'town_route': 'Town10HD ~520 m -> cruise target 60 km/h -> slow before curves -> endpoint stop.',
                    'planning_commands': '60 -> 30 km/h -> stop -> resume -> emergency stop -> resume -> planning dropout.',
                    'camera_capture': 'Record real front-camera images on Town10HD; environment=' + args.weather}
        print(f'Waiting for external /planning publisher on ROS domain {args.domain_id}; brake held until valid input.'
              if args.external_planner else 'Testing: ' + messages[args.profile], flush=True)
        deadline = time.monotonic() + args.timeout
        next_report = time.monotonic()
        while True:
            session.check()
            rows = read_rows(output / 'telemetry.csv')
            stop_phases = ('PLANNING_DROPOUT', 'TARGET_TIMEOUT', 'ROUTE_END_STOP',
                           'ROUTE_COMPLETE', 'ROUTE_TIMEOUT', 'ROUTE_ABORT', 'COMMAND_ABORT')
            dropout = [r for r in rows if r['phase'] in stop_phases or
                       (args.profile in ('town_route', 'planning_commands', 'camera_capture') and
                        r['reason'].startswith(('demo_', 'collision_', 'planning_multiple')))]
            if rows and time.monotonic() >= next_report:
                print(f'{rows[-1]["phase"]}: {float(rows[-1]["speed_mps"])*3.6:.1f} km/h, '
                      f'distance={float(rows[-1]["distance_m"]):.1f} m, {rows[-1]["reason"]}', flush=True)
                if capture and (output/'front_camera/capture_status.json').exists():
                    status = json.loads((output/'front_camera/capture_status.json').read_text())
                    print(f'Camera: {status["saved"]} PNG frames saved; dropped={status["dropped"]}', flush=True)
                next_report = time.monotonic()+2
            stop_observation = 3 if args.profile == 'low_speed' else 6
            if dropout and float(dropout[-1]['sim_time'])-float(dropout[0]['sim_time']) >= stop_observation:
                break
            if time.monotonic() > deadline:
                if args.external_planner:
                    break
                raise TimeoutError('Driving test timed out; inspect node logs and telemetry.csv')
            time.sleep(0.25)
        if args.external_planner:
            result.update(status='RECORDED', note='External planner session saved without scripted-trial grading')
        elif args.profile == 'planning_commands':
            result['checks'], result['metrics'] = evaluate_planning_trial(rows, read_plans(output/'planning.jsonl'))
        elif args.profile in ('town_route', 'camera_capture'):
            result['checks'], result['metrics'] = evaluate_town_route(rows)
        elif args.profile == 'speed60':
            result['checks'], result['metrics'] = evaluate_speed_trial(rows)
        else:
            result['checks'] = evaluate(rows)
        if not args.external_planner:
            result['status'] = 'PASS' if all(result['checks'].values()) else 'FAIL'
        result['carla_driving_verified'] = result['status'] == 'PASS'
    except KeyboardInterrupt:
        result.update(status='INTERRUPTED', stage=stage, error='Stopped by user')
    except Exception as exc:
        result.update(stage=stage, error=f'{type(exc).__name__}: {exc}')
    finally:
        session.close()
        if capture:
            from .camera_data import inspect_capture
            report = inspect_capture(output)
            result['capture'] = report
            result['dataset_integrity_verified'] = report['integrity_verified']
            if result['status'] == 'PASS' and not report['integrity_verified']:
                result.update(status='FAIL', error='Camera dataset integrity checks failed')
            result['carla_driving_verified'] = bool(result.get('checks')) and all(result['checks'].values())
        (output / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print(f'Result: {output / "result.json"}', flush=True)
    if capture and (output/'front_camera/preview.html').exists():
        print(f'Open for visual review: {output / "front_camera/preview.html"}', flush=True)
    return 0 if result['status'] in ('PASS', 'RECORDED') else 1


if __name__ == '__main__':
    raise SystemExit(main())
