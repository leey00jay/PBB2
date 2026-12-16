"""요청이 이어지는 동안 1.5~4초간 한 번 울린다. 재생기가 없으면 요청만 기록한다."""
import math
import shutil
import struct
import subprocess
import time
import wave
from pathlib import Path


HORN_SECONDS = 1.5  # 최소 재생 시간. S5 평가가 진입 전 재생 시작을 인정하는 구간이기도 하다.
MAX_HORN_SECONDS = 4.0


def make_beep(path, seconds=HORN_SECONDS, freq=420.0, rate=22050):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        count = round(seconds * rate)
        fade = max(1, round(.020 * rate))
        for i in range(count):
            # 두 음을 섞어 경적 비슷하게
            v = 0.5 * math.sin(2 * math.pi * freq * i / rate) + 0.3 * math.sin(2 * math.pi * freq * 1.26 * i / rate)
            gain = min(1.0, i / fade, (count - 1 - i) / fade)
            frames += struct.pack('<h', int(9000 * v * gain))
        w.writeframes(bytes(frames))


class Horn:
    def __init__(self, folder, enabled=True, min_gap=3.0):
        self.min_gap = min_gap
        self.last = -1e9
        self.active = False
        self.played = 0
        self.requests = 0
        self.player = None
        self.file = Path(folder) / 'horn.wav'
        if enabled:
            for name in ('paplay', 'aplay', 'pw-play'):
                if shutil.which(name):
                    self.player = name
                    break
        if self.player:
            try:
                # 틱이 지연되어도 파일 끝에서 재생이 멈춘다.
                make_beep(self.file, seconds=MAX_HORN_SECONDS)
            except OSError:
                self.player = None
        self.proc = None
        self.stopping = False

    def _stop(self):
        # 주행 틱에서 재생기 종료를 기다리지 않는다.
        if self.proc is not None and not self.stopping:
            self.stopping = True
            if self.proc.poll() is None:
                self.proc.terminate()

    def honk(self, requested):
        """매 틱 요청 상태를 받아 재생을 시작한 틱에만 True를 돌려준다."""
        now = time.monotonic()
        if self.proc is not None and self.stopping and self.proc.poll() is not None:
            self.proc = None
        if now >= self.last + MAX_HORN_SECONDS or (not requested and now >= self.last + HORN_SECONDS):
            self._stop()
        if not requested:
            self.active = False
            return False
        self.requests += 1
        if self.active:
            return False
        # 3초 안에 다시 눌러도 요청이 이어지는 동안 뒤늦게 울리지 않는다.
        self.active = True
        if self.player is None or now - self.last < self.min_gap:
            return False
        try:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen([self.player, str(self.file)], stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
                self.stopping = False
                self.last = now
                self.played += 1
                return True
        except OSError:
            self.player = None
        return False

    def close(self):
        self._stop()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
