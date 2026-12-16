"""종료 시그널/원격 정리 지연을 통신 없이 재현한다."""
import io
import json
import signal
import subprocess
from types import MethodType, SimpleNamespace as NS

import pytest

from pbb_world import carla_server, launcher
from pbb_world.live_recording import RecordingSink
from test_live_recording import CFG, ROUTE


def make_node(tmp_path):
    from pbb_world.bridge import WorldBridge
    node = NS(run_dir=tmp_path, hooks=[], actors=[], original=None, world=None,
              collision_log=[{'frame': 1}], telemetry=None,
              get_logger=lambda: NS(warning=lambda *_: None))
    node._shutdown_stage = MethodType(WorldBridge._shutdown_stage, node)
    node.recording = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    node.recording.on_imu(1, 1., (1., 2., 3.), (0., 0., 0.))
    node.rig = NS(workers={'imu': NS(thread=NS(is_alive=lambda: False))},
        status=lambda: {'imu': {'count': 1, 'dropped': 0, 'error': None}})
    return node


def test_checkpoint_precedes_remote_stop_and_is_never_complete(tmp_path):
    from pbb_world.bridge import WorldBridge
    node = make_node(tmp_path)
    def stop():
        status = json.loads((tmp_path / 'recording/recording_status.json').read_text())
        assert status['finalized'] is False and not status['complete_for_published_samples']
        assert (tmp_path / 'collisions.json').exists()
        raise TimeoutError('synthetic remote stop timeout')
    node.rig.stop = stop
    node.rig.destroy = lambda **kwargs: None
    WorldBridge.close(node)
    status = json.loads((tmp_path / 'recording/recording_status.json').read_text())
    assert status['finalized'] is True and not status['complete_for_published_samples']
    assert not status['sensor_workers_stopped']


def test_recording_is_saved_before_slow_actor_cleanup(tmp_path, monkeypatch):
    from pbb_world import bridge
    node = make_node(tmp_path)
    node.rig.stop = lambda: None
    node.rig.destroy = lambda **kwargs: None
    def remote_close():
        status = json.loads((tmp_path / 'recording/recording_status.json').read_text())
        assert status['finalized'] and status['complete_for_published_samples']
        assert status['counts']['imu']['written'] == 1
        assert (tmp_path / 'sensor_status.json').exists()
        raise TimeoutError('synthetic actor cleanup timeout')
    node.hooks = [NS(close=remote_close)]
    monkeypatch.setattr(bridge, 'destroy_actors', lambda _: None)
    bridge.WorldBridge.close(node)
    stages = json.loads((tmp_path / 'bridge_shutdown.json').read_text())['stages']
    assert [s['stage'] for s in stages].index('local_record_cleanup_finished') < [s['stage'] for s in stages].index('director_cleanup')
    assert any(s['stage'] == 'director_cleanup_error' for s in stages)


@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
def test_bridge_drains_before_ros_context_shutdown(monkeypatch, sig):
    from pbb_world import bridge
    calls = []
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    def init(**kwargs):
        assert kwargs['signal_handler_options'] == bridge.SignalHandlerOptions.NO
        calls.append('init')
    def spin(node):
        signal.getsignal(sig)(sig, None)
    monkeypatch.setattr(bridge.rclpy, 'init', init)
    monkeypatch.setattr(bridge.rclpy, 'spin', spin)
    monkeypatch.setattr(bridge.rclpy, 'ok', lambda: True)
    monkeypatch.setattr(bridge.rclpy, 'shutdown', lambda: calls.append('ros_shutdown'))
    monkeypatch.setattr(bridge, 'WorldBridge', lambda: NS(close=lambda: calls.append('drain'),
                                                        destroy_node=lambda: calls.append('destroy_node')))
    bridge.main([])
    assert calls == ['init', 'drain', 'destroy_node', 'ros_shutdown']
    assert all(signal.getsignal(s) == previous[s] for s in previous)


def test_stop_process_reports_escalation_and_exit_code(monkeypatch):
    sent, waits = [], []
    proc = NS(pid=123, returncode=None)
    proc.poll = lambda: proc.returncode
    def wait(timeout):
        waits.append(timeout)
        if len(waits) < 3:
            raise subprocess.TimeoutExpired('synthetic child', timeout)
        proc.returncode = -signal.SIGKILL
    proc.wait = wait
    monkeypatch.setattr(carla_server.os, 'killpg', lambda pid, sig: sent.append(sig))
    report = carla_server.stop_process(proc, waits=(45, 4, 2))
    assert waits == [45, 4, 2]
    assert report['signals_sent'] == ['SIGINT', 'SIGTERM', 'SIGKILL']
    assert report['wait_timeouts'] == ['SIGINT', 'SIGTERM']
    assert report['returncode'] == -9 and not report['alive']


def test_launcher_reserves_bounded_drain_budget_and_keeps_server_last(monkeypatch, tmp_path):
    procs = launcher.Procs(tmp_path, {})
    calls = []
    for name in ('carla', 'bridge', 'perception'):
        procs.items.append((name, NS(name=name), io.StringIO()))
    def stop(proc, waits):
        calls.append((proc.name, waits))
        return {'alive': False, 'returncode': 0, 'signals_sent': ['SIGINT']}
    monkeypatch.setattr(launcher, 'stop_process', stop)
    assert procs.stop_all() == []
    assert calls == [('perception', (10, 4, 2)), ('bridge', (45, 4, 2)), ('carla', (10, 4, 2))]
    assert [r['name'] for r in procs.shutdown_records] == ['perception', 'bridge', 'carla']


def test_sensor_stop_drains_before_any_actor_destroy():
    from pbb_world.sensors import SensorRig
    calls = []
    rig = SensorRig.__new__(SensorRig)
    rig.sensors = [NS(stop=lambda: calls.append('stop'), destroy=lambda: calls.append('destroy'))]
    rig.workers = {'front': NS(close=lambda: calls.append('drain'))}
    rig.stop()
    assert calls == ['stop', 'drain']
    rig.destroy(stop=False)
    assert calls == ['stop', 'drain', 'destroy']


@pytest.mark.parametrize('stop_fails', [False, True])
def test_sensor_stop_failure_and_late_callback_cannot_claim_complete(tmp_path, stop_fails):
    from pbb_world.sensors import SensorRig, Worker
    recorder = RecordingSink(tmp_path / 'recording', CFG, ROUTE)
    worker = Worker('imu', recorder.on_imu)
    rig = SensorRig.__new__(SensorRig)
    rig.workers = {'imu': worker}
    def stop():
        if stop_fails:
            raise RuntimeError('synthetic stop failure')
    rig.sensors = [NS(id=7, stop=stop)]
    worker.put((1, 1., (0., 0., 0.), (0., 0., 0.)))
    rig.stop()
    assert not worker.put((2, 2., (0., 0., 0.), (0., 0., 0.)))
    status = rig.status()
    assert status['imu']['late_after_stop'] == status['imu']['dropped'] == 1
    assert status['producer_stop']['producer_stop_confirmed'] is False
    if stop_fails:
        assert 'synthetic stop failure' in status['producer_stop']['error']
    status['imu']['worker_alive'] = worker.thread.is_alive()
    final = recorder.close(sensor_status=status)
    assert final['sensor_workers_stopped']
    assert not final['sensor_producers_stopped'] and not final['complete_for_published_samples']
    assert final['counts']['imu']['written'] == 1
