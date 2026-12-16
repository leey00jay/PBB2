import cv2
import numpy as np


CAMERA_TIMEOUT = 1.0000001
GAP = .5
STAMP_EPS = 1e-7


def _blocked_cells(energy, reference):
    return (energy < 1.) | ((energy < .3*reference) & (energy < 18))


def status(now, last, start, blocked=False, *, camera=True):
    age = now - (start if last is None else last)
    # 영상은 지연 중 지도 경로를 쓴다. 라이다·IMU의 시간 기준은 그대로 둔다.
    timeout = CAMERA_TIMEOUT if camera else .500000001
    if blocked or age > timeout:
        return 'FAILED'
    return 'STALE' if last is None or age > .200000001 else 'OK'


class CameraHealth:
    def __init__(self):
        self.reference = None
        self.previous_mask = None
        self.peak = 0
        self.count = 0
        self.last = None
        self.ratio = 0.
        self.failed = False

    def update(self, image, stamp):
        if self.last is not None and stamp <= self.last:
            return self.failed
        dt = 0. if self.last is None else stamp-self.last
        self.last = stamp
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        # 16×9칸. 경계선 한 줄이 칸 전체의 선명도를 높이지 않게 제한한다.
        energy = np.minimum(lap*lap,900).reshape(9,60,16,60).mean(axis=(1,3))
        if self.reference is None:
            self.reference = energy
        # 그늘 진입처럼 밝은 곳까지 절반 이하로 어두워지고 장면의 명암은
        # 남았을 때만 노출 변화를 검사한다. 라플라시안 에너지는 밝기 배율의
        # 제곱에 비례한다. 보정 후에도 가림이 의심되면 기준을 바꾸지 않는다.
        peak = int(gray.max())
        if dt >= GAP-STAMP_EPS and 0 < peak <= .5*self.peak:
            levels = cv2.resize(gray, (16, 9), interpolation=cv2.INTER_AREA)
            scaled = self.reference * (peak/self.peak)**2
            # 칸 평균의 명암 차가 작으면 균일한 얼룩이나 잡음일 수 있다.
            if np.ptp(levels) >= max(8, .25*peak) and _blocked_cells(energy, scaled).mean() < .25:
                self.reference = energy
        self.peak = peak
        mask = _blocked_cells(energy, self.reference)
        ratio = float(mask.mean())
        # 0.5초가 0.500000008초로 찍히기도 한다. 더 긴 틈에서는 같은 칸이
        # 25% 이상 가려져야 한다. 고장 확정 전에만 1초 이내의 확산을 요구한다.
        gap = dt > GAP+STAMP_EPS
        if gap:
            same_region = (mask & self.previous_mask).mean() >= .25
            growing = dt <= CAMERA_TIMEOUT and ratio > self.ratio
            if not (same_region and (self.failed or growing)):
                self.count = 0
        self.previous_mask = mask
        self.ratio = ratio
        # 가림이 커지는 앞 두 장도 세되, 최종 실패 판정은 45% 이상일 때만 한다.
        self.count = self.count+1 if ratio >= .25 else 0
        if ratio < .45 and not (gap and ratio >= .25):
            self.reference = .85*self.reference + .15*energy
        self.failed = self.count >= 3 and ratio >= .45
        return self.failed
