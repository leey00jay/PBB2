"""Keep a dedicated CARLA map open for a separately launched teammate client."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .startup import wait_for_server


def check_ports(port):
    """Never attach to, reset, or kill an existing CARLA session."""
    for number in range(port, port + 3):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(('0.0.0.0', number))
            except OSError as exc:
                raise RuntimeError(
                    f'포트 {number} 사용 불가: {exc}. 기존 CARLA 실행 터미널에서 '
                    'Ctrl+C로 종료하거나 --port 옵션을 사용하세요.') from exc


def prepare_world(client, carla, map_name):
    """Initialize only our new server; leave subsequent settings to the client."""
    client.set_timeout(90.0)
    world = client.load_world(map_name)
    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    settings.no_rendering_mode = False
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    actors = world.get_actors()
    counts = {name: len(actors.filter(pattern)) for name, pattern in (
        ('vehicles', 'vehicle.*'), ('sensors', 'sensor.*'), ('walkers', 'walker.*'))}
    if any(counts.values()):
        raise RuntimeError(f'빈 맵 초기화 중 예상하지 못한 액터 발견: {counts}')
    return {'map': world.get_map().name, 'initial_actor_counts': counts,
            'initial_synchronous_mode': False}


def stop_server(process):
    """Signal only the process group started by this launcher."""
    if process is None or process.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 6), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=timeout)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def main():
    parser = argparse.ArgumentParser(description='CARLA 맵만 실행 (차량/센서/ROS 노드 생성 없음)')
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--carla-root', type=Path, default=Path('/home/leey00jae/CARLA'))
    parser.add_argument('--map', default='Town10HD')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--timeout', type=float, default=300, help='서버 시작 대기 시간(초)')
    parser.add_argument('--gpu', choices=('nvidia', 'auto'), default='nvidia')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65533 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('port: 1024..65533, timeout: 양의 유한한 초 값')
    output = args.project_dir.resolve() / 'runs' / ('map_only_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    process, stream = None, None
    result = {'status': 'ERROR', 'host': '127.0.0.1', 'port': args.port,
              'mode': 'map_only', 'ready_reached': False}

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    original_sigterm = signal.signal(signal.SIGTERM, interrupted)
    try:
        check_ports(args.port)
        import carla
        binary = args.carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
        if not binary.is_file():
            raise FileNotFoundError(binary)
        environment = os.environ.copy()
        if args.gpu == 'nvidia':
            gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
            (output / 'gpu_status.log').write_text(gpu.stdout + gpu.stderr)
            if gpu.returncode:
                raise RuntimeError('GPU 확인 실패. gpu_status.log를 확인하세요.')
            icd = Path('/usr/share/vulkan/icd.d/nvidia_icd.json')
            if not icd.is_file():
                raise FileNotFoundError(icd)
            environment.update(__NV_PRIME_RENDER_OFFLOAD='1',
                __VK_LAYER_NV_optimus='NVIDIA_only', __GLX_VENDOR_LIBRARY_NAME='nvidia',
                VK_ICD_FILENAMES=str(icd), VK_DRIVER_FILES=str(icd))
        command = [str(binary), 'CarlaUE4', f'-carla-rpc-port={args.port}',
                   '-quality-level=Low', '-windowed', '-ResX=960', '-ResY=540',
                   '-nosound', '-log', '-stdout', '-FullStdOutLogOutput',
                   '-abslog=' + str(output / 'carla_engine.log')]
        if args.gpu == 'nvidia':
            command.append('-graphicsadapter=0')
        (output / 'launch.json').write_text(json.dumps({'command': command}, indent=2) + '\n')
        print(f'CARLA 맵만 실행합니다. 로그: {output}', flush=True)
        stream = (output / 'carla.log').open('w')
        process = subprocess.Popen(command, cwd=args.carla_root, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)

        def check_server():
            if process.poll() is not None:
                raise RuntimeError(f'CARLA 종료 코드 {process.returncode}. carla.log를 확인하세요.')

        version = wait_for_server(carla.Client, check_server, '127.0.0.1', args.port, args.timeout, output)
        client = carla.Client('127.0.0.1', args.port, 1)
        if version != client.get_client_version():
            raise RuntimeError(f'CARLA 버전 불일치: 서버={version}, Python={client.get_client_version()}')
        print(f'서버 연결 완료. {args.map} 맵을 불러오는 중입니다.', flush=True)
        world_info = prepare_world(client, carla, args.map)
        del client
        result.update(world_info, ready_reached=True, status='READY', server_version=version)
        (output / 'ready.json').write_text(json.dumps(result, indent=2) + '\n')
        print(f'READY: {world_info["map"]} / 127.0.0.1:{args.port}\n'
              '초기 차량 0, 센서 0. 별도 터미널에서 인지 코드를 실행하세요.\n'
              '이 터미널은 열어 두세요. Ctrl+C로 이 CARLA 서버를 종료합니다.', flush=True)
        while process.poll() is None:
            time.sleep(0.5)
        if process.returncode:
            raise RuntimeError(f'CARLA 종료 코드 {process.returncode}. carla.log를 확인하세요.')
        result['status'] = 'CLOSED'
        return 0
    except KeyboardInterrupt:
        result['status'] = 'STOPPED'
        print('\n맵 전용 CARLA를 종료합니다.', flush=True)
        return 0
    except Exception as exc:
        result.update(status='ERROR', error=str(exc))
        print(f'실행 실패: {exc}\n로그: {output}', file=sys.stderr, flush=True)
        return 1
    finally:
        # A second Ctrl+C must not skip cleanup and leave an orphaned server.
        old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            stop_server(process)
            if stream is not None:
                stream.close()
            (output / 'session.json').write_text(json.dumps(result, indent=2) + '\n')
        finally:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)


if __name__ == '__main__':
    raise SystemExit(main())
