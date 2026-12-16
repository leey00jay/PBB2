"""실행 관리자: CARLA 서버 -> 브리지(+연출기) -> 인지·판단·제어 -> 화면. 끝나면 자기가 띄운 것만 정리.

run_demo.sh 가 이 모듈을 부른다.
"""
import argparse
import csv
import json
import os
import secrets
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import window_layout
from .carla_server import port_free, start_server, wait_server, stop_process

PACKAGES = ['pbb_world', 'pbb_perception', 'pbb_planning', 'pbb_control']
CONFIG_NAMES = ('route', 'scenario', 'traffic_lights', 'sensors', 'planning', 'perception', 'control')


class Procs:
    def __init__(self, run_dir, env):
        self.run_dir, self.env = run_dir, env
        self.items = []   # (이름, 프로세스, 로그)
        self.shutdown_records = []

    def start(self, name, cmd):
        log = (self.run_dir / f'{name}.log').open('w')
        try:
            proc = subprocess.Popen(cmd, env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=self.env['PBB_PROJECT_DIR'])
        except BaseException:
            log.close()
            raise
        self.items.append((name, proc, log))
        return proc

    def get(self, name):
        for n, p, _ in self.items:
            if n == name:
                return p
        return None

    def dead(self):
        return [(n, p.returncode) for n, p, _ in self.items if p.poll() is not None]

    def stop_all(self, startup=False):
        # 나중에 띄운 것부터 끈다 (브리지가 액터를 지우고, 서버는 마지막)
        errors = []
        for name, proc, log in reversed(self.items):
            try:
                waits = (45, 4, 2) if name == 'bridge' else (10, 4, 2)
                report = stop_process(proc, waits=(3, 2, 1) if startup else waits)
                if isinstance(report, dict):
                    self.shutdown_records.append(dict(report, name=name))
                    if report.get('alive'):
                        errors.append(f'{name}: process still alive after SIGKILL wait')
            except Exception as exc:
                errors.append(f'{name}: {type(exc).__name__}: {exc}')
            finally:
                log.close()
        return errors


class Terminated(Exception):
    pass


def on_terminate(signum, frame):
    raise Terminated('sigterm')


def outcome(reason):
    """기록 유무와 정상 완료를 구분한다. 셸에서도 중단을 알아볼 수 있게 한다."""
    if reason in ('scenario_end', 'zone_end'):
        return 'RECORDED', 0
    if reason in ('timeout', 's4_timeout'):
        return 'TIMEOUT', 124
    if reason == 'ctrl_c':
        return 'INTERRUPTED', 130
    if reason == 'sigterm':
        return 'INTERRUPTED', 143
    if reason == 'hud_closed':
        return 'ABORTED', 130
    return 'ERROR', 1


def completion_reason(path):
    data = json.loads(path.read_text())
    reason = data.get('reason')
    if reason == 'zone_end':
        return 'zone_end'
    if reason == 's4_timeout':
        return 's4_timeout'
    if reason in ('stopped_after_s4', 'route_end'):
        return 'scenario_end'
    raise ValueError('run_end.json 종료 사유 없음/잘못됨')


def check_configuration(manifest, project, run_dir, stage):
    changed = []
    for name in CONFIG_NAMES:
        filename = f'{name}.json'
        try:
            if (project / 'config' / filename).read_bytes() != (run_dir / 'config' / filename).read_bytes():
                changed.append(filename)
        except OSError:
            changed.append(filename)
    manifest['config_checks'].append({'stage': stage, 'changed': changed})
    manifest['configuration_unchanged'] = all(not c['changed'] for c in manifest['config_checks'])
    (run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return changed


def module_exists(project, module):
    pkg, mod = module.split('.')
    return (project / 'ros2_ws/src' / pkg / pkg / (mod + '.py')).is_file()


def read_last_row(path):
    try:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        return rows[-1] if rows else None
    except (OSError, csv.Error):
        return None


def wait_port_free(port, timeout=15):
    end = time.monotonic() + timeout
    while not port_free(port):
        if time.monotonic() >= end:
            raise TimeoutError(f'포트 {port}~{port + 2} 해제 시간 초과 (startup.json 확인)')
        time.sleep(0.3)


def start_until_ready(args, project, procs, bridge, manifest, startup, window_size=None):
    run_dir = procs.run_dir
    ready = run_dir / 'ready.json'
    for attempt in (1, 2):
        server = None
        if not args.no_server:
            if attempt == 1:
                print('CARLA 켜는 중...', flush=True)
            else:
                wait_port_free(args.port)
                time.sleep(5.0)  # 포트 해제 뒤 추가 대기. start_server가 포트를 다시 확인한다.
                print('CARLA가 켜지다 꺼졌습니다. 다시 켭니다.', flush=True)
                startup['retried'] = True
                (run_dir / 'startup.json').write_text(json.dumps(startup, indent=1, ensure_ascii=False) + '\n')
            if args.headless:
                server = start_server(args.port, run_dir, headless=True)
            else:
                server = start_server(args.port, run_dir, headless=False,
                                      position=args.window_positions[2:], res=window_size or (960, 540))
            procs.items.append(('carla', server, open(os.devnull, 'w')))
            if window_size is not None:
                window_layout.move_async(server, args.window_positions[2:], window_size)
        stage = 'server'
        try:
            if server is not None:
                wait_server(args.port, server, timeout=180)
            if check_configuration(manifest, project, run_dir, 'before_bridge'):
                raise RuntimeError('시작 중 설정 변경됨. 설정을 고정한 뒤 새 실행 필요')
            print('CARLA 연결됨. 브리지 시작', flush=True)
            stage = 'bridge'
            child = procs.start('bridge', bridge)
            end = time.monotonic() + 180
            while not ready.exists():
                if server is not None and server.poll() is not None:
                    raise RuntimeError('CARLA가 브리지 준비 중 꺼짐 (carla.log 확인)')
                if child.poll() is not None:
                    raise RuntimeError('브리지가 시작 중 꺼짐 (bridge.log 확인)')
                if time.monotonic() > end:
                    raise TimeoutError('브리지 준비 시간 초과 (bridge.log 확인)')
                time.sleep(0.3)
            return json.loads(ready.read_text())
        except (RuntimeError, TimeoutError) as exc:
            code = server.poll() if server is not None else None
            if code is None or ready.exists() or not manifest['configuration_unchanged']:
                raise
            log = run_dir / 'carla.log'
            cause = ''
            if log.is_file():
                with log.open(errors='replace') as f:
                    cause = next((line.strip()[:300] for line in f if 'Exception thrown:' in line
                                  or 'Signal ' in line), '')
            failure = dict(attempt=attempt, stage=stage, returncode=code,
                           reason=str(exc), detail=cause, log='carla.log')
            startup['failures'].append(failure)
            if attempt == 2:
                raise RuntimeError('CARLA가 다시 꺼졌습니다. carla.log 확인') from exc
            errors = procs.stop_all(startup=True)
            if errors:
                raise RuntimeError('시작 중 정리 실패 (bridge.log 확인) ' + ', '.join(errors)) from exc
            procs.items.clear()
            failure['process_shutdown'] = procs.shutdown_records
            procs.shutdown_records = []
            if ready.exists():
                raise
            # 첫 시도의 로그와 미완성 녹화를 두 번째 실행에서 읽거나 덮어쓰지 않는다.
            archive = run_dir / 'startup_failed_1'
            archive.mkdir()
            for path in list(run_dir.iterdir()):
                if path.name not in (archive.name, 'config', 'run_manifest.json', 'code_commit.txt'):
                    path.rename(archive / path.name)
            failure['log'] = 'startup_failed_1/carla.log'
            (archive / 'failure.json').write_text(json.dumps(failure, indent=1, ensure_ascii=False) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description='한계상황 시연 실행')
    ap.add_argument('--project-dir', default=os.getcwd())
    ap.add_argument('--traffic', choices=['on', 'off'], default='on', help='배경 교통 (기본 on)')
    ap.add_argument('--seed', type=int, help='실행 번호 (생략하면 매번 새 번호)')
    ap.add_argument('--port', type=int, default=2100)
    ap.add_argument('--domain-id', type=int, default=42)
    ap.add_argument('--zone', default='', choices=['', 'S1', 'S2', 'S3', 'S5', 'S4'])
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--no-arrange', action='store_true', help='두 창 자동 배치 끄기')
    ap.add_argument('--window-positions', type=int, nargs=4,
                    metavar=('HUD_X', 'HUD_Y', 'CARLA_X', 'CARLA_Y'),
                    help='두 창의 왼쪽 위 위치(픽셀). 지정한 좌표가 자동 계산보다 우선')
    ap.add_argument('--no-hud', action='store_true')
    ap.add_argument('--record-sensors', action='store_true', help='발행한 센서를 recording/에 비동기로 기록')
    ap.add_argument('--timeout', type=float, default=480.0, help='실제 시간(초)')
    ap.add_argument('--speed-kmh', type=float, default=0.0, help='판단 정상 속도 (0이면 config/planning.json)')
    ap.add_argument('--no-slip-comp', action='store_true')
    ap.add_argument('--no-director', action='store_true', help='사건 없이 주행만')
    ap.add_argument('--no-server', action='store_true', help='이미 켜진 CARLA 사용')
    ap.add_argument('--nodes', default='auto', help='auto 또는 쉼표 목록(perception,planning,control) 또는 none')
    ap.add_argument('--map-only', action='store_true', help='판단을 지도 경로만으로 (뼈대 통합용)')
    ap.add_argument('--name', default='demo')
    args = ap.parse_args(argv)
    if args.timeout <= 0:
        ap.error('--timeout은 0보다 커야 함')
    if args.seed is None:
        args.seed = secrets.randbits(31)
    if not 0 <= args.seed < 2**63:
        ap.error('--seed는 0 이상 2^63 미만의 정수')
    print(f'실행 번호(seed): {args.seed}', flush=True)
    window_size = None
    if args.headless:
        del args.window_positions, args.no_arrange  # 창 없는 실행은 기존 설정 기록을 유지한다.
    else:
        positions = (0, 0, 960, 0)
        if not (args.no_arrange or args.no_server or args.no_hud):
            arrangement = window_layout.detect()
            if arrangement:
                positions, window_size = arrangement
        args.window_positions = args.window_positions or list(positions)

    project = Path(args.project_dir).resolve()
    run_dir = project / 'runs' / f'{args.name}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    run_dir.mkdir(parents=True)
    env = dict(os.environ)
    paths = [str(project / 'ros2_ws/src' / p) for p in PACKAGES]
    env.update(ROS_DOMAIN_ID=str(args.domain_id), ROS_LOCALHOST_ONLY='1', PBB_RUN_DIR=str(run_dir),
               PBB_PROJECT_DIR=str(project), ROS_LOG_DIR=str(run_dir / 'ros_logs'), PYTHONUNBUFFERED='1',
               PYTHONPATH=':'.join(paths + [env.get('PYTHONPATH', '')]).rstrip(':'))
    py = sys.executable
    procs = Procs(run_dir, env)
    result = {'status': 'ERROR', 'run_dir': str(run_dir), 'args': vars(args),
              'startup': {'retried': False, 'failures': []},
              'started': datetime.now().isoformat(timespec='seconds')}
    manifest = {'seed': args.seed, 'args': vars(args), 'started': result['started'], 'config_checks': [],
                'configuration_unchanged': False}
    end_reason = ''
    exit_code = 1
    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.signal(signal.SIGTERM, on_terminate)
    print(f'기록 폴더: {run_dir}', flush=True)
    try:
        # 재평가는 실행 당시의 설정으로 한다. 읽기 전용 원본은 바꾸지 않는다.
        config_dir = run_dir / 'config'
        config_dir.mkdir()
        for name in CONFIG_NAMES:
            shutil.copyfile(project / 'config' / f'{name}.json', config_dir / f'{name}.json')
        check_configuration(manifest, project, run_dir, 'snapshot_created')
        bridge = [py, '-m', 'pbb_world.bridge', '--ros-args',
                  '-p', f'seed:={args.seed}', '-p', f'port:={args.port}', '-p', f'project_dir:={project}',
                  '-p', f'background_traffic:={"true" if args.traffic == "on" else "false"}',
                  '-p', f'director:={"false" if args.no_director else "true"}',
                  '-p', f'record_sensors:={"true" if args.record_sensors else "false"}',
                  '-p', f'follow_camera:={"false" if args.headless else "true"}']
        if args.zone:
            bridge += ['-p', f'zone:={args.zone}']
        info = start_until_ready(args, project, procs, bridge, manifest, result['startup'], window_size)
        result['ready'] = info
        if info.get('seed', args.seed) != args.seed:
            raise RuntimeError('브리지 실행 번호 불일치')
        manifest['choices'] = info.get('choices', {})
        if 'server_map' in info:
            manifest['server_map'] = info['server_map']
        if check_configuration(manifest, project, run_dir, 'before_autonomy'):
            raise RuntimeError('시작 중 설정 변경됨. 설정을 고정한 뒤 새 실행 필요')
        # 다른 노드 (있으면)
        wanted = ['perception', 'planning', 'control'] if args.nodes == 'auto' else \
            ([] if args.nodes == 'none' else args.nodes.split(','))
        sim = ['-p', 'use_sim_time:=true']
        if 'perception' in wanted and module_exists(project, 'pbb_perception.perception_node'):
            procs.start('perception', [py, '-m', 'pbb_perception.perception_node', '--ros-args', *sim,
                                       '-p', f'project_dir:={project}'])
        if 'planning' in wanted and module_exists(project, 'pbb_planning.planning_node'):
            cmd = [py, '-m', 'pbb_planning.planning_node', '--ros-args', *sim, '-p', f'project_dir:={project}']
            if args.speed_kmh > 0:
                cmd += ['-p', f'normal_speed_kmh:={args.speed_kmh}']
            if args.map_only:
                cmd += ['-p', 'map_only:=true']
            procs.start('planning', cmd)
        if 'control' in wanted and module_exists(project, 'pbb_control.control_node'):
            extra = []
            if args.speed_kmh > 30:
                extra = ['-p', f'max_speed_mps:={min(14.0, args.speed_kmh / 3.6 + 1.0):.2f}']
            procs.start('control', [py, '-m', 'pbb_control.control_node', '--ros-args', *sim, *extra,
                                    '-p', f'project_dir:={project}',
                                    '-p', f'wheelbase_m:={info["wheelbase_m"]}',
                                    '-p', f'max_steer_angle_rad:={info["max_steer_angle_rad"]}',
                                    '-p', "steering_curve_json:='" + json.dumps(info['steering_curve_kmh']) + "'",
                                    '-p', f'slip_compensation:={"false" if args.no_slip_comp else "true"}'])
        if not args.no_hud and not args.headless and module_exists(project, 'pbb_world.hud'):
            x, y = args.window_positions[:2]
            size = []
            if window_size:
                size = ['-p', f'window_width:={window_size[0]}', '-p', f'window_height:={window_size[1]}']
            procs.start('hud', [py, '-m', 'pbb_world.hud', '--ros-args', *sim, *size,
                                '-p', f'window_x:={x}', '-p', f'window_y:={y}'])
        started = [n for n, _, _ in procs.items if n != 'carla']
        print('실행 중: ' + ', '.join(started) + '  (끝내려면 Ctrl+C)', flush=True)
        deadline = time.monotonic() + args.timeout
        next_print = 0.0
        while True:
            dead = procs.dead()
            if dead:
                name, code = dead[0]
                end_reason = 'hud_closed' if name == 'hud' and code == 0 else f'{name}_exited_{code}'
                break
            if time.monotonic() > deadline:
                end_reason = 'timeout'
                break
            done = run_dir / 'run_end.json'
            if done.exists():
                end_reason = completion_reason(done)
                break
            if time.monotonic() >= next_print:
                row = read_last_row(run_dir / 'telemetry.csv')
                if row:
                    print(f"{row['zone'] or '-':3s} s={float(row['route_s']):5.0f}m  "
                          f"{float(row['speed_mps']) * 3.6:4.1f}km/h  {row['reason']}", flush=True)
                next_print = time.monotonic() + 5.0
            time.sleep(0.5)
    except KeyboardInterrupt:
        end_reason = 'ctrl_c'
    except Terminated:
        end_reason = 'sigterm'
    except TimeoutError as exc:
        end_reason = 'timeout'
        result['error'] = str(exc)
        print('오류: ' + result['error'], flush=True)
    except Exception as exc:
        end_reason = 'error'
        result['error'] = f'{type(exc).__name__}: {exc}'
        print('오류: ' + result['error'], flush=True)
    finally:
        print('정리 중...', flush=True)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        failed = result['startup']['failures']
        if failed and failed[-1]['attempt'] == 2:
            cleanup_errors = procs.stop_all(startup=True)
        else:
            cleanup_errors = procs.stop_all()
        (run_dir / 'startup.json').write_text(json.dumps(result['startup'], indent=1, ensure_ascii=False) + '\n')
        result['process_shutdown'] = procs.shutdown_records
        if cleanup_errors:
            result['cleanup_errors'] = cleanup_errors
        result['status'], exit_code = outcome(end_reason)
        if cleanup_errors:
            result['status'], exit_code = 'ERROR', 1
        check_configuration(manifest, project, run_dir, 'after_shutdown')
        if not manifest['configuration_unchanged']:
            result['status'], exit_code = 'INVALID_CONFIGURATION', 1
            result['configuration_changes'] = sorted({name for check in manifest['config_checks']
                                                       for name in check['changed']})
        result['end_reason'] = end_reason
        result['finished'] = datetime.now().isoformat(timespec='seconds')
        if args.record_sensors:
            try:
                result['sensor_recording'] = json.loads((run_dir / 'recording/recording_status.json').read_text())
            except (OSError, ValueError) as exc:
                result['sensor_recording'] = {'complete_for_published_samples': False,
                                             'error': f'최종 센서 기록 상태 없음: {type(exc).__name__}: {exc}'}
        try:
            from .evaluate import evaluate_run
            result['evaluation'] = evaluate_run(run_dir, project, termination=end_reason)
            if result['evaluation']['pass_all'] and result['status'] == 'RECORDED':
                result['status'] = 'RUN_PASS'
        except Exception as exc:
            result['evaluation_error'] = f'{type(exc).__name__}: {exc}'
        (run_dir / 'result.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        print(f'끝: {end_reason or result["status"]}. 결과: {run_dir / "result.json"}', flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
