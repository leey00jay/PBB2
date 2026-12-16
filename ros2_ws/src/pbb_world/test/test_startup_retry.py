"""서버와 브리지는 통신하지 않는 파이썬 자식 프로세스로 대체한다."""
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from pbb_world import launcher


@pytest.mark.parametrize('mode,servers,bridges,exit_code', [
    ('before_connection', 2, 1, 0),
    ('before_ready', 2, 2, 0),
    ('late_ready', 1, 1, 1),
    ('twice', 2, 2, 1),
    ('after_ready', 1, 1, 1),
    ('bridge_only', 1, 1, 1),
    ('busy', 1, 1, 124),
    ('external', 0, 1, 1),
])
def test_startup_retry(monkeypatch, tmp_path, capsys, mode, servers, bridges, exit_code):
    (tmp_path / 'config').mkdir()
    for name in launcher.CONFIG_NAMES:
        (tmp_path / 'config' / (name + '.json')).write_text('{}')
    children, nodes, probes = [], [], []
    retry_delays = []
    start = launcher.Procs.start
    stop_all = launcher.Procs.stop_all

    def server(port, folder, headless):
        assert len(retry_delays) == len(children)
        if children:
            assert all(p.poll() is not None for p in children + nodes)
            assert len(probes) == 2
            assert not (folder / 'recording').exists()
            assert not (folder / 'run_end.json').exists()
        script = 'import time; time.sleep(30)'
        if mode == 'before_connection' and not children:
            script = 'print("Signal 11 caught."); raise SystemExit(11)'
        if mode == 'before_ready' and not children:
            script = ('import time; from pathlib import Path\n'
                      'while not Path("recording").exists(): time.sleep(.01)\n'
                      'time.sleep(.05)\nprint("Signal 11 caught.")\nraise SystemExit(11)')
        with (folder / 'carla.log').open('w') as log:
            proc = subprocess.Popen([sys.executable, '-c', script], cwd=folder, stdout=log, start_new_session=True)
        children.append(proc)
        return proc

    def wait(port, proc, timeout):
        if mode == 'before_connection' and len(children) == 1:
            assert proc.wait(timeout=3) == 11
            raise RuntimeError('CARLA 서버가 시작 중에 꺼짐 (carla.log 확인)')

    def bridge(self, name, cmd):
        assert name == 'bridge'
        folder = self.run_dir
        proc = start(self, name, [sys.executable, '-c', 'import time; time.sleep(30)'])
        nodes.append(proc)
        if mode in ('bridge_only', 'external'):
            proc.terminate()
            proc.wait(timeout=3)
        elif mode == 'after_ready':
            (folder / 'ready.json').write_text('{}')
            children[-1].terminate()
            children[-1].wait(timeout=3)
        elif mode == 'twice' or (len(children) == 1 and mode in ('before_ready', 'busy', 'late_ready')):
            (folder / 'recording').mkdir()
            (folder / 'run_end.json').write_text('{"reason":"s4_timeout"}')
            if mode != 'before_ready':
                (folder / 'carla.log').write_text('Exception thrown: close: Bad file descriptor\n')
                children[-1].terminate()
                children[-1].wait(timeout=3)
        else:
            (folder / 'ready.json').write_text('{}')
            (folder / 'run_end.json').write_text('{"reason":"zone_end"}')
        return proc

    def port_free(port):
        assert all(p.poll() is not None for p in children + nodes)
        probes.append(port)
        return len(probes) > 1 and mode != 'busy'

    def sleep(seconds):
        if seconds == 5.0:
            assert len(probes) == 2 and len(children) == 1
            retry_delays.append(seconds)
        else:
            time.sleep(seconds)

    def stop(self, startup=False):
        if mode == 'late_ready' and startup:
            (self.run_dir / 'ready.json').write_text('{}')
        return stop_all(self, startup)

    monkeypatch.setattr(launcher, 'start_server', server)
    monkeypatch.setattr(launcher, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    monkeypatch.setattr(launcher, 'wait_server', wait)
    monkeypatch.setattr(launcher, 'port_free', port_free)
    monkeypatch.setattr(launcher.Procs, 'start', bridge)
    monkeypatch.setattr(launcher.Procs, 'stop_all', stop)
    monkeypatch.setattr('pbb_world.evaluate.evaluate_run', lambda *a, **kw: {'pass_all': False})
    if mode == 'busy':
        wait_free = launcher.wait_port_free
        monkeypatch.setattr(launcher, 'wait_port_free', lambda port: wait_free(port, timeout=0))
    args = ['--project-dir', str(tmp_path), '--headless', '--nodes', 'none']
    if mode == 'external':
        args.append('--no-server')
    t0 = time.monotonic()
    assert launcher.main(args) == exit_code
    assert time.monotonic() - t0 < 10
    folder = next((tmp_path / 'runs').iterdir())
    result = json.loads((folder / 'result.json').read_text())
    startup = result['startup']
    assert json.loads((folder / 'startup.json').read_text()) == startup
    assert len(children) == servers and len(nodes) == bridges
    assert retry_delays == ([5.0] if servers == 2 else [])
    assert all(p.poll() is not None for p in children + nodes)
    assert startup['retried'] is (servers == 2)
    text = capsys.readouterr().out
    assert text.count('CARLA가 켜지다 꺼졌습니다. 다시 켭니다.') == int(servers == 2)
    if servers == 2 or mode == 'busy':
        first = startup['failures'][0]
        assert first['returncode'] in (11, -15)
        assert first['detail'] in (folder / first['log']).read_text() and first['detail']
        assert (folder / 'startup_failed_1/failure.json').is_file()
        if mode != 'before_connection':
            assert (folder / 'startup_failed_1/recording').is_dir()
            assert (folder / 'startup_failed_1/bridge.log').is_file()
            assert [p['name'] for p in first['process_shutdown']] == ['bridge', 'carla']
    elif mode == 'late_ready':
        assert len(startup['failures']) == 1 and not probes
    else:
        assert startup['failures'] == [] and not probes
    if mode == 'twice':
        assert len(startup['failures']) == 2 and 'carla.log' in text
    if mode == 'after_ready':
        assert result['end_reason'] == 'carla_exited_-15'
    if not exit_code:
        assert result['status'] == 'RECORDED'
        assert result['end_reason'] == 'zone_end'
        assert [p['name'] for p in result['process_shutdown']] == ['bridge', 'carla']
