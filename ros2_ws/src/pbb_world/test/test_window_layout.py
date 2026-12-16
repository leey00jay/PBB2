"""창을 열거나 X 서버에 접속하지 않고 배치와 실패 경로를 확인한다."""
import ctypes as C
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from pbb_world import launcher, window_layout as layout


@pytest.mark.parametrize('area, expected', [
    ((0, 27, 1920, 1053), ((0, 263, 960, 263), (960, 540))),
    ((0, 0, 1366, 768), ((5, 175, 688, 175), (672, 378))),
    ((0, 0, 1280, 720), ((0, 160, 640, 160), (640, 360))),
    ((0, 0, 1024, 768), ((0, 220, 512, 220), (512, 288))),
    ((-1920, 20, 1920, 400), ((-1760, 20, -800, 20), (640, 360))),
])
def test_fit(area, expected):
    x, y, width, height = area
    result = layout.layout(*area)
    assert result == expected
    (left, top, right, other_top), (w, h) = result
    assert x <= left < left + w <= x + width // 2 <= right < right + w <= x + width
    assert y <= top == other_top and top + h + 40 <= y + height
    assert w * 9 == h * 16


@pytest.mark.parametrize('bits, values', [(32, [0, 27, 1920, 1053]), (8, b'CarlaUE4')])
def test_read_and_free_x_property(bits, values):
    lib = Mock()
    buffer = (C.c_ulong * len(values))(*values) if bits == 32 else C.create_string_buffer(values)

    def read(*args):
        C.cast(args[8], C.POINTER(C.c_int))[0] = bits
        C.cast(args[9], C.POINTER(C.c_ulong))[0] = len(values)
        C.cast(args[11], C.POINTER(C.c_void_p))[0] = C.addressof(buffer)
        return 0

    lib.XGetWindowProperty.side_effect = read
    assert layout._property(lib, 10, 1, b'property') == values
    lib.XFree.assert_called_once()


def test_current_desktop_and_missing_workarea(monkeypatch):
    lib = Mock()
    lib.XDisplayWidth.return_value, lib.XDisplayHeight.return_value = 1280, 720
    props = {b'_NET_WORKAREA': [0, 0, 100, 200, 0, 27, 1920, 1053], b'_NET_CURRENT_DESKTOP': [1]}
    monkeypatch.setattr(layout, '_property', lambda lib, d, win, key: props.get(key, []))
    assert layout._workarea(lib, 1, 2) == (0, 27, 1920, 1053)
    props.clear()
    assert layout._workarea(lib, 1, 2) == (0, 0, 1280, 720)


def test_client_title_and_pid(monkeypatch):
    lib = Mock()
    props = {(1, b'_NET_CLIENT_LIST'): [2, 3, 4],
             (2, b'_NET_WM_NAME'): b'CarlaUE4 - Linux', (2, b'_NET_WM_PID'): [25],
             (3, b'_NET_WM_NAME'): b'CarlaUE4', (3, b'_NET_WM_PID'): [99],
             (4, b'_NET_WM_NAME'): b'PBB demo'}
    monkeypatch.setattr(layout, '_property', lambda lib, d, win, key: props.get((win, key), []))
    assert layout._move(lib, 10, 1, 25, 960, 263, 960, 540) == 1
    lib.XMoveResizeWindow.assert_called_once_with(10, 2, 960, 263, 960, 540)
    assert layout._move(lib, 10, 1, 26, 960, 263, 960, 540) == 0
    assert lib.XMoveResizeWindow.call_count == 1


def test_tree_and_legacy_title(monkeypatch):
    lib = Mock()
    wins = (layout.Window * 1)(3)
    name = C.create_string_buffer(b'CarlaUE4')

    def tree(d, win, root, parent, children, count):
        C.cast(children, C.POINTER(C.POINTER(layout.Window)))[0] = wins
        C.cast(count, C.POINTER(layout.UInt))[0] = 1
        return 1

    def fetch(d, win, title):
        C.cast(title, C.POINTER(C.c_char_p))[0] = C.cast(name, C.c_char_p)
        return 1

    lib.XQueryTree.side_effect = tree
    lib.XFetchName.side_effect = fetch
    monkeypatch.setattr(layout, '_property', lambda *args: [])
    assert layout._move(lib, 10, 1, 25, 640, 160, 640, 360) == 1
    lib.XMoveResizeWindow.assert_called_once_with(10, 3, 640, 160, 640, 360)
    assert lib.XFree.call_count == 2


@pytest.mark.parametrize('error', [OSError('libX11.so.6'), subprocess.CalledProcessError(1, 'X11'),
                                   subprocess.TimeoutExpired('X11', 2)])
def test_detect_failure(monkeypatch, capsys, error):
    monkeypatch.setenv('DISPLAY', ':fake')
    if isinstance(error, OSError):
        monkeypatch.setattr(layout.C, 'CDLL', Mock(side_effect=error))
        monkeypatch.setattr(layout, '_query', layout._library)
    else:
        monkeypatch.setattr(layout.subprocess, 'run', Mock(side_effect=error))
    assert layout.detect() is None
    assert len(capsys.readouterr().out.splitlines()) == 1


@pytest.mark.parametrize('mode, calls, elapsed, warnings', [
    ('missing', 120, 60, 1), ('found', 3, 1, 0), ('exited', 1, .5, 0), ('error', 1, 0, 1),
])
def test_poll(monkeypatch, capsys, mode, calls, elapsed, warnings):
    clock = SimpleNamespace(now=0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, 'now', clock.now + seconds)
    monkeypatch.setattr(layout, 'time', clock)
    server = Mock(pid=12)
    server.poll.side_effect = lambda: 11 if mode == 'exited' and clock.now else None
    query = Mock(return_value=b'0')
    if mode == 'found':
        query.side_effect = [b'0', b'0', b'1']
    if mode == 'error':
        query.side_effect = subprocess.CalledProcessError(1, 'X11')
    monkeypatch.setattr(layout, '_query', query)
    layout._move_when_visible(server, (960, 263), (960, 540))
    assert query.call_count == calls and clock.now == elapsed
    assert query.call_args.args == (12, 960, 263, 960, 540)
    assert len(capsys.readouterr().out.splitlines()) == warnings


def test_retry_moves_each_server(monkeypatch, tmp_path):
    args = SimpleNamespace(no_server=False, port=2200, headless=False, window_positions=[0, 160, 640, 160])
    procs = launcher.Procs(tmp_path, {})
    first, second = Mock(pid=12), Mock(pid=34)
    first.poll.return_value = 11
    second.poll.return_value = None
    thread = Mock()
    monkeypatch.setattr(layout.threading, 'Thread', thread)
    monkeypatch.setattr(launcher, 'start_server', Mock(side_effect=[first, second]))
    monkeypatch.setattr(launcher, 'wait_server', Mock(side_effect=[RuntimeError('exit'), None]))
    monkeypatch.setattr(launcher, 'stop_process', Mock())
    monkeypatch.setattr(launcher, 'wait_port_free', Mock())
    monkeypatch.setattr(launcher, 'time', SimpleNamespace(sleep=Mock(), monotonic=lambda: 0))
    monkeypatch.setattr(launcher, 'check_configuration', Mock(return_value=[]))
    monkeypatch.setattr(procs, 'start', lambda *args: (tmp_path / 'ready.json').write_text('{}'))
    try:
        assert launcher.start_until_ready(args, tmp_path, procs, [], {'configuration_unchanged': True},
                                          {'failures': []}, (640, 360)) == {}
    finally:
        procs.stop_all()
    assert thread.call_args_list == [
        call(target=layout._move_when_visible, args=(proc, [640, 160], (640, 360)), daemon=True)
        for proc in (first, second)]
    assert thread.return_value.start.call_count == 2
