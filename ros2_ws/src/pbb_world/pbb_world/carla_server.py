"""CARLA 서버 켜고 끄기. 자기가 띄운 프로세스만 끈다."""
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

CARLA_ROOT = Path('/home/leey00jae/CARLA')
SERVER_MAP = 'Town10HD_Opt'
GC_PURGE_INTERVAL_S = 900  # 주행 중 주기적인 멈춤을 줄이도록 시연 시간보다 길게 둔다.


def gpu_env(env):
    # 노트북 NVIDIA 그래픽 사용 (이 프로세스에만)
    icd = Path('/usr/share/vulkan/icd.d/nvidia_icd.json')
    env = dict(env)
    if icd.is_file():
        env.update(__NV_PRIME_RENDER_OFFLOAD='1', __VK_LAYER_NV_optimus='NVIDIA_only',
                   __GLX_VENDOR_LIBRARY_NAME='nvidia', VK_ICD_FILENAMES=str(icd),
                   VK_DRIVER_FILES=str(icd))
    return env


def port_free(port):
    # 누가 듣고 있으면 사용 중 (TIME_WAIT 은 무시)
    for p in (port, port + 1, port + 2):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(('127.0.0.1', p)) == 0:
                return False
    return True


def start_server(port, log_dir, headless=True, quality='Low', res=(960, 540), position=(960, 0)):
    if not port_free(port):
        raise RuntimeError(f'포트 {port} 사용 중. 다른 CARLA가 켜져 있음')
    binary = CARLA_ROOT / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    # 기본 지도에서 시작 직후 지도를 교체하지 않도록 서버에 시작 지도를 넘긴다.
    cmd = [str(binary), 'CarlaUE4', f'/Game/Carla/Maps/{SERVER_MAP}',
           f'-carla-rpc-port={port}', f'-quality-level={quality}',
           f'-ini:Engine:[/Script/Engine.GarbageCollectionSettings]:gc.TimeBetweenPurgingPendingKillObjects={GC_PURGE_INTERVAL_S}',
           '-windowed', f'-ResX={res[0]}', f'-ResY={res[1]}', '-nosound', '-graphicsadapter=0']
    if headless:
        cmd.append('-RenderOffScreen')
    else:
        cmd += [f'-WinX={position[0]}', f'-WinY={position[1]}']
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / 'carla.log').open('w')
    proc = subprocess.Popen(cmd, cwd=str(CARLA_ROOT), env=gpu_env(os.environ), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    return proc


def wait_server(port, proc, timeout=120.0):
    import carla
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError('CARLA 서버가 시작 중에 꺼짐 (carla.log 확인)')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1.0):
                pass
            client = carla.Client('127.0.0.1', port, 1)
            client.set_timeout(5.0)
            version = client.get_server_version()
            del client
            return version
        except (OSError, RuntimeError):
            time.sleep(1.0)
    raise TimeoutError('CARLA 서버 연결 시간 초과 (carla.log 확인)')


def stop_process(proc, waits=(8, 4, 2)):
    # SIGINT -> SIGTERM -> SIGKILL, 자기 프로세스 그룹만
    started = time.monotonic()
    report = {'pid': getattr(proc, 'pid', None), 'signals_sent': [], 'wait_timeouts': []}
    def finished():
        report.update(returncode=proc.poll() if proc is not None else None,
                      alive=proc is not None and proc.poll() is None,
                      elapsed_s=round(time.monotonic() - started, 3))
        return report
    if proc is None or proc.poll() is not None:
        return finished()
    for sig, wait in zip((signal.SIGINT, signal.SIGTERM, signal.SIGKILL), waits):
        try:
            os.killpg(proc.pid, sig)
            report['signals_sent'].append(sig.name)
            proc.wait(timeout=wait)
            return finished()
        except subprocess.TimeoutExpired:
            report['wait_timeouts'].append(sig.name)
            continue
        except ProcessLookupError:
            return finished()
    return finished()


def load_town(client, name=SERVER_MAP, timeout=120.0):
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != name.rsplit('/', 1)[-1]:
        client.set_timeout(timeout)
        world = client.load_world(name)
        client.set_timeout(20.0)
    return world
