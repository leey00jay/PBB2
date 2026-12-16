"""실제 장치를 사용하지 않고 경적의 파형과 재생 시작 틱을 확인한다."""
import math
import struct
import subprocess
import wave
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from pbb_world import horn


def test_two_tones_same_level_with_20ms_fades(tmp_path):
    path = tmp_path / 'sound.wav'
    horn.make_beep(path)
    with wave.open(str(path), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 22050)
        n = wav.getnframes()
        assert n == 33075
        samples = struct.unpack(f'<{n}h', wav.readframes(n))
    assert samples[0] == samples[-1] == 0
    for i, sample in enumerate(samples):
        angle = 2 * math.pi * 420 * i / 22050
        tone = .5 * math.sin(angle) + .3 * math.sin(angle * 1.26)
        expected = 9000 * tone * min(1, i / 441, (n - 1 - i) / 441)
        assert abs(sample - expected) <= 1.000001


@pytest.fixture
def audio(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=10.)
    clock.monotonic = lambda: clock.now
    player = Mock()
    player.return_value.poll.return_value = 0
    monkeypatch.setattr(horn, 'time', clock)
    monkeypatch.setattr(horn.shutil, 'which', lambda name: '/fake/paplay')
    monkeypatch.setattr(horn, 'subprocess', SimpleNamespace(Popen=player, DEVNULL=subprocess.DEVNULL,
                                                           TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(horn, 'make_beep', Mock())
    return horn.Horn(tmp_path), clock, player


@pytest.mark.parametrize('ticks', [42, 100])
def test_held_request_starts_only_on_first_tick(audio, ticks):
    sound, clock, player = audio
    starts = []
    for i in range(ticks):
        clock.now = 10 + .05 * i
        if sound.honk(True):
            starts.append(i)
    assert starts == [0]
    assert sound.requests == ticks and sound.played == player.call_count == 1


@pytest.mark.parametrize('duration,stop', [(2.5, 2.5), (.3, 1.5), (10., 4.)])
def test_stop_at_request_end_with_minimum_and_maximum(audio, duration, stop):
    sound, clock, player = audio
    horn.make_beep.assert_called_once_with(sound.file, seconds=4.)
    proc = player.return_value
    proc.poll.return_value = None
    stops = []
    proc.terminate.side_effect = lambda: stops.append(clock.now - 10.)
    starts = []
    for tick in range(205):
        clock.now = 10. + tick * .05
        if sound.honk(tick < round(duration * 20)):
            starts.append(tick)
    assert starts == [0] and stops == [stop]
    assert player.call_count == sound.played == 1
    proc.wait.assert_not_called()
    sound.close()
    assert stops == [stop]


def test_s12_c_gap_during_minimum_does_not_split_sound(audio):
    sound, clock, player = audio
    proc = player.return_value
    proc.poll.return_value = None
    for dt, request in [(0., True), (.092, False), (.193, True), (1.51, True)]:
        clock.now = 10. + dt
        assert sound.honk(request) == (dt == 0.)
        proc.terminate.assert_not_called()
    clock.now = 11.89
    assert not sound.honk(False)
    proc.terminate.assert_called_once_with()
    assert player.call_count == 1


@pytest.mark.parametrize('gap, expected', [(2.999, False), (3., True), (3.05, True)])
def test_restart_requires_new_request_and_minimum_gap(audio, gap, expected):
    sound, clock, player = audio
    assert sound.honk(True)
    assert not sound.honk(False)
    clock.now = 10 + gap
    assert sound.honk(True) is expected
    clock.now = 20
    assert not sound.honk(True)
    assert player.call_count == 1 + int(expected)


def test_suppressed_request_does_not_move_last_start(audio):
    sound, clock, player = audio
    assert sound.honk(True)
    for t in (11, 12.99):
        clock.now = t
        assert not sound.honk(False)
        assert not sound.honk(True)
    assert not sound.honk(False)
    clock.now = 13.
    assert sound.honk(True)
    assert player.call_count == 2


@pytest.mark.parametrize('enabled', [False, True])
def test_missing_player_records_request_only(audio, tmp_path, monkeypatch, enabled):
    _, _, player = audio
    monkeypatch.setattr(horn.shutil, 'which', lambda name: None)
    sound = horn.Horn(tmp_path, enabled=enabled)
    assert not any([sound.honk(value) for value in (True, True, False, True)])
    assert sound.requests == 3 and sound.played == 0 and sound.player is None
    assert not sound.file.exists()
    player.assert_not_called()
    sound.close()


def test_cannot_start_player_does_not_report_sound(audio):
    sound, _, player = audio
    player.side_effect = OSError('no player')
    assert not sound.honk(True)
    assert sound.played == 0 and sound.player is None
    sound.close()


def test_busy_player_and_cleanup_after_timeout(audio):
    sound, clock, player = audio
    proc = player.return_value
    proc.poll.return_value = None
    assert sound.honk(True)
    assert not sound.honk(False)
    clock.now += 4.
    assert not sound.honk(True)
    assert player.call_count == 1
    proc.wait.side_effect = [subprocess.TimeoutExpired('paplay', 1), 0]
    sound.close()
    proc.terminate.assert_called_once_with()
    proc.kill.assert_called_once_with()
    assert proc.wait.call_args_list == [call(timeout=1.), call(timeout=1.)]
