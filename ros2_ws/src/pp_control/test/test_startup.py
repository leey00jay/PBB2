"""Regression checks for delayed startup and failed RPC connections, without a GPU."""
from contextlib import nullcontext
import json
from unittest.mock import Mock

import pytest

from pp_control import startup


@pytest.fixture
def simulated_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(startup.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(startup.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+seconds))
    return now


def read_log(path):
    return [json.loads(line) for line in (path/'startup.jsonl').read_text().splitlines()]


def test_does_not_create_rpc_client_until_tcp_is_listening(tmp_path, monkeypatch, simulated_clock):
    def connect(*args, **kwargs):
        if simulated_clock[0] < 1.0:
            raise ConnectionRefusedError('Server still loading')
        return nullcontext()
    monkeypatch.setattr(startup.socket, 'create_connection', connect)
    healthy = Mock()
    healthy.get_server_version.return_value = '0.9.16'
    factory = Mock(return_value=healthy)
    version = startup.wait_for_server(factory, lambda: None, '127.0.0.1', 2100, 5, tmp_path)
    assert version == '0.9.16'
    factory.assert_called_once()
    assert [row['phase'] for row in read_log(tmp_path)] == ['tcp_wait', 'tcp_wait', 'ready']


def test_first_rpc_failure_does_not_poison_later_connection(tmp_path, monkeypatch, simulated_clock):
    monkeypatch.setattr(startup.socket, 'create_connection', lambda *a, **k: nullcontext())
    failed = Mock()
    failed.get_server_version.side_effect = RuntimeError('Initial connection failed permanently')
    recovered = Mock()
    recovered.get_server_version.return_value = '0.9.16'
    factory = Mock(side_effect=[failed, recovered])
    assert startup.wait_for_server(factory, lambda: None, '127.0.0.1', 2100, 5, tmp_path) == '0.9.16'
    assert factory.call_count == 2
    failed.get_server_version.assert_called_once()
    recovered.get_server_version.assert_called_once()
    assert [row['phase'] for row in read_log(tmp_path)] == ['rpc_wait', 'ready']


@pytest.mark.parametrize('phase', ['tcp_wait', 'rpc_wait'])
def test_timeout_records_which_layer_failed(phase, tmp_path, monkeypatch, simulated_clock):
    def connect(*args, **kwargs):
        if phase == 'tcp_wait':
            raise ConnectionRefusedError('Port closed')
        return nullcontext()
    monkeypatch.setattr(startup.socket, 'create_connection', connect)
    client = Mock()
    client.get_server_version.side_effect = RuntimeError('RPC version timed out')
    with pytest.raises(TimeoutError, match=phase):
        startup.wait_for_server(Mock(return_value=client), lambda: None, '127.0.0.1', 2100, 1, tmp_path)
    assert read_log(tmp_path)[-1]['phase'] == phase
    assert read_log(tmp_path)[-1]['error']


def test_server_exit_aborts_wait_immediately(tmp_path, monkeypatch, simulated_clock):
    connect = Mock()
    monkeypatch.setattr(startup.socket, 'create_connection', connect)
    check = Mock(side_effect=RuntimeError('CARLA process exited'))
    with pytest.raises(RuntimeError, match='process exited'):
        startup.wait_for_server(Mock(), check, '127.0.0.1', 2100, 5, tmp_path)
    connect.assert_not_called()


def test_socket_permission_error_is_not_retried(tmp_path, monkeypatch, simulated_clock):
    connect = Mock(side_effect=PermissionError('Restricted environment'))
    monkeypatch.setattr(startup.socket, 'create_connection', connect)
    with pytest.raises(PermissionError):
        startup.wait_for_server(Mock(), lambda: None, '127.0.0.1', 2100, 5, tmp_path)
    connect.assert_called_once()
