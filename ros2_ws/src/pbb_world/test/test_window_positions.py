"""실제 창·서버·ROS 없이 두 창의 시작 위치를 확인한다."""
import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from pbb_world import carla_server, launcher

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize('options, display, positions, auto', [
    ([], False, [0, 0, 960, 0], False),
    (['--window-positions', '-960', '45', '20', '50'], False, [-960, 45, 20, 50], False),
    (['--headless'], True, None, False),
    (['--headless', '--window-positions', '10', '20', '30', '40'], True, None, False),
    (['--no-arrange'], True, [0, 0, 960, 0], False),
    ([], True, [5, 175, 688, 175], True),
    (['--window-positions', '11', '22', '33', '44'], True, [11, 22, 33, 44], True),
])
def test_window_commands(monkeypatch, tmp_path, options, display, positions, auto):
    if display:
        monkeypatch.setenv('DISPLAY', ':fake')
    else:
        monkeypatch.delenv('DISPLAY', raising=False)
    area = Mock(return_value=b'0 0 1366 768')
    move = Mock()
    monkeypatch.setattr(launcher.window_layout, '_query', area)
    monkeypatch.setattr(launcher.window_layout, 'move_async', move)
    (tmp_path / 'config').mkdir()
    for name in launcher.CONFIG_NAMES:
        (tmp_path / 'config' / (name + '.json')).write_text('{}')
    commands = {}

    def start(self, name, cmd):
        commands[name] = cmd
        if name == 'bridge':
            (self.run_dir / 'ready.json').write_text('{}')
            (self.run_dir / 'run_end.json').write_text('{"reason":"zone_end"}')

    popen = Mock()
    popen.return_value.poll.return_value = None
    monkeypatch.setattr(carla_server, 'port_free', lambda port: True)
    monkeypatch.setattr(carla_server.subprocess, 'Popen', popen)
    monkeypatch.setattr(launcher, 'wait_server', Mock())
    monkeypatch.setattr(launcher, 'stop_process', Mock(return_value={'alive': False}))
    monkeypatch.setattr(launcher.Procs, 'start', start)
    monkeypatch.setattr(launcher, 'module_exists', lambda project, module: module == 'pbb_world.hud')
    monkeypatch.setattr('pbb_world.evaluate.evaluate_run', Mock(return_value={'pass_all': False}))
    assert launcher.main(['--project-dir', str(tmp_path), '--nodes', 'none', *options]) == 0
    cmd = popen.call_args.args[0]
    args = json.loads(next((tmp_path/'runs').glob('*/run_manifest.json')).read_text())['args']
    flags = [arg for arg in cmd if arg.startswith(('-WinX', '-WinY'))]
    if auto:
        area.assert_called_once_with()
        move.assert_called_once_with(popen.return_value, positions[2:], (672, 378))
        assert '-ResX=672' in cmd and '-ResY=378' in cmd
        assert commands['hud'][-8:-4] == ['-p', 'window_width:=672', '-p', 'window_height:=378']
    else:
        area.assert_not_called()
        move.assert_not_called()
        assert '-ResX=960' in cmd and '-ResY=540' in cmd
    if positions is None:
        assert flags == [] and '-RenderOffScreen' in cmd
        assert 'hud' not in commands and 'window_positions' not in args
    else:
        x, y, cx, cy = positions
        assert args['window_positions'] == positions
        assert flags == [f'-WinX={cx}', f'-WinY={cy}']
        assert commands['hud'][-4:] == ['-p', f'window_x:={x}', '-p', f'window_y:={y}']


@pytest.mark.parametrize('position, unsupported', [(None, False), ((-960, 45), False), ((0, 0), True)])
def test_hud_moves_once_after_resize(monkeypatch, position, unsupported):
    hud = pytest.importorskip('pbb_world.hud')
    monkeypatch.setenv('PBB_PROJECT_DIR', str(ROOT))
    monkeypatch.setattr(hud.Node, '__init__', lambda *args: None)
    monkeypatch.setattr(hud, 'Clock', Mock())
    for method in ('create_subscription', 'create_timer', 'get_logger'):
        monkeypatch.setattr(hud.Hud, method, Mock())
    params = dict(zip(('window_x', 'window_y'), position or ()))
    size = (960, 540) if position is None else (672, 378)
    if position is not None:
        params.update(window_width=size[0], window_height=size[1])
    monkeypatch.setattr(hud.Hud, 'declare_parameter', lambda self, key, default: Mock(value=params.get(key, default)))
    windows = Mock()
    for method in ('namedWindow', 'resizeWindow', 'moveWindow'):
        monkeypatch.setattr(hud.cv2, method, getattr(windows, method))
    if unsupported:
        windows.moveWindow.side_effect = hud.cv2.error('unsupported')
    node = hud.Hud()
    assert windows.mock_calls == [
        call.namedWindow('PBB demo', hud.cv2.WINDOW_NORMAL),
        call.resizeWindow('PBB demo', *size),
        call.moveWindow('PBB demo', *(position or (0, 0))),
    ]
    assert node.get_logger().warning.called == unsupported
    assert node.create_timer.called
