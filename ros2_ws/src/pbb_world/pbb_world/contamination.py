"""S4 전방 카메라 오염: 영상에 먹물/페인트/물방울이 번지는 효과. 발행 전에 덧칠한다.

시작 후 grow_s 초 동안 커지고 그 뒤로는 그대로 유지된다. CARLA 없이 시험 가능.
"""
import math

import cv2
import numpy as np


class Contamination:
    def __init__(self, width, height, style='ink', grow_s=2.5, seed=7, final_cover=0.75):
        self.w, self.h = width, height
        self.style = style
        self.grow_s = grow_s
        self.start = None
        rng = np.random.default_rng(seed)
        # 얼룩 중심 몇 개 (화면 가운데 쪽에 더 많이)
        n = 9
        self.blobs = []
        for i in range(n):
            cx = rng.uniform(0.15, 0.85) * width
            cy = rng.uniform(0.2, 0.85) * height
            r = rng.uniform(0.18, 0.32) * width
            self.blobs.append((cx, cy, r, rng.uniform(0.0, 0.6)))   # 마지막 값: 나타나는 늦음(비율)
        # 가장자리 들쭉날쭉한 잡음
        noise = rng.random((height // 8 + 1, width // 8 + 1)).astype(np.float32)
        noise = cv2.resize(cv2.GaussianBlur(noise, (5, 5), 0), (width, height))
        edge = (noise.ravel() - 0.5) * 0.6
        self.final_cover = final_cover
        colors = {'ink': (15, 10, 10), 'paint': (40, 120, 230), 'water': None}
        self.color = colors.get(style, (15, 10, 10))
        self.bands = self._prepare_bands(edge)
        self.final = self.mask(1.)

    @staticmethod
    def _radius(r, start, p):
        return max(1., r * math.sqrt((p - start) / (1. - start)))

    def _prepare_bands(self, edge):
        """진행 구간마다 변할 수 있는 픽셀만 고른다. 진행값 자체는 양자화하지 않는다."""
        xx = np.arange(self.w, dtype=np.float32)
        yy = np.arange(self.h, dtype=np.float32)[:, None]
        fields = [(r, delay * 0.5, np.sqrt((xx - cx)**2 + (yy - cy)**2).ravel())
                  for cx, cy, r, delay in self.blobs]
        bands = []
        opaque = np.zeros(self.w * self.h, dtype=bool)
        # 각 얼룩은 커지기만 한다. 시작 때 이미 불투명하거나 끝에도 투명하면 계산을 생략한다.
        count = 8
        for i in range(1, count + 1):
            end = i / count
            active = []
            next_opaque = opaque.copy()
            for r, start, distance in fields:
                if end <= start:
                    continue
                upper = (1.15 - (distance / self._radius(r, start, end) - edge)) * 4.
                idx = np.flatnonzero((upper > 0.) & ~opaque)
                if idx.size:
                    active.append((r, start, idx, distance[idx], edge[idx]))
                next_opaque |= upper >= 1.
            bands.append((opaque, active))
            opaque = next_opaque
        return bands

    def begin(self, t):
        self.start = t

    def progress(self, t):
        if self.start is None:
            return 0.0
        return max(0.0, min(1.0, (t - self.start) / self.grow_s))

    def mask(self, p):
        """0..1 알파 마스크. p는 진행(0..1)."""
        p = max(0., min(1., p))
        opaque, active = self.bands[min(int(p * len(self.bands)), len(self.bands) - 1)]
        m = opaque.astype(np.float32)
        for r, start, idx, distance, edge in active:
            if p <= start:
                continue
            alpha = (1.15 - (distance / self._radius(r, start, p) - edge)) * 4.
            m[idx] = np.maximum(m[idx], np.minimum(alpha, 1.))
        return m.reshape(self.h, self.w)

    def apply(self, bgr, t):
        p = self.progress(t)
        if p <= 0:
            return bgr
        mask = self.final if p >= 1. else self.mask(p)
        blur = cv2.GaussianBlur(bgr, (0, 0), 12) if self.color is None else None
        # 한 번에 64행만 합성해 임시 배열을 작게 유지한다. float32 연산 순서와 uint8 버림은 그대로다.
        out = np.empty_like(bgr)
        for top in range(0, self.h, 64):
            rows = slice(top, top + 64)
            channels = cv2.split(bgr[rows])
            if blur is None:
                alpha = 0.97 * mask[rows]
                overlay = self.color
            else:
                alpha = mask[rows]
                overlay = cv2.split(blur[rows])
            keep = 1. - alpha
            for channel, tint in zip(channels, overlay):
                value = channel * keep
                value += tint * alpha
                channel[:] = value
            cv2.merge(channels, dst=out[rows])
        return out

    def covered_fraction(self, p=1.0):
        return float(((self.final if p >= 1. else self.mask(p)) > 0.5).mean())
