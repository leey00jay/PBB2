"""경로의 거리 s와 오른쪽이 양수인 횡거리 d (m)."""
from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Road:
    width: float = 3.5
    shoulder: float = 0.0
    junction: bool = False
    road_id: int = 0
    lane_id: int = -1
    # 오른쪽에 주행 차로가 하나 더 있는 경우 그 폭
    right_lane: float = 0.0


@dataclass(frozen=True)
class Signal:
    signal_id: str
    s: float
    point: tuple


class Route:
    # 설정이 없는 임시 지도와 기존 호출의 기본값.
    DEFAULT_CURVE_ACCEL = 2.

    def __init__(self, xyz, roads=None, *, curve_lateral_accel_mps2=DEFAULT_CURVE_ACCEL):
        if not math.isfinite(curve_lateral_accel_mps2) or curve_lateral_accel_mps2 <= 0.:
            raise ValueError('곡선 횡가속도 오류')
        self.xyz = np.asarray(xyz, dtype=float)
        if (self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or len(xyz) < 2
                or not np.isfinite(self.xyz).all()):
            raise ValueError('경로 좌표 오류')
        self.roads = list(roads) if roads is not None else [Road()] * len(xyz)
        if len(self.roads) != len(xyz):
            raise ValueError('경로와 도로 정보 길이 불일치')
        self.signals = []
        self.ice_zone = None
        self.xy = self.xyz[:, :2]
        delta = np.diff(self.xy, axis=0)
        self.ds = np.linalg.norm(delta, axis=1)
        if np.any(self.ds < 0.001):
            raise ValueError('경로 중복점')
        self.s = np.r_[0., self.ds.cumsum()]
        self.length = float(self.s[-1])
        self.tangent = delta / self.ds[:, None]
        chord = self.xy[2:] - self.xy[:-2]
        turn = np.diff(self.tangent, axis=0)
        self.curvature = np.zeros(len(xyz))
        self.curvature[1:-1] = (2 * np.abs(
            self.tangent[:-1, 0]*turn[:, 1] - self.tangent[:-1, 1]*turn[:, 0])
            / np.maximum(np.linalg.norm(chord, axis=1), 1e-6))
        # v² k를 제한하고 다음 커브와 종점까지 1.5 m/s²로 감속 가능하게 역산
        self.limit2 = curve_lateral_accel_mps2 / np.maximum(self.curvature, 1e-6)
        self.limit2[-1] = 0.
        for i in reversed(range(len(self.ds))):
            self.limit2[i] = min(self.limit2[i], self.limit2[i+1] + 3*self.ds[i])

    def index(self, s):
        return max(0, min(len(self.ds)-1, bisect_right(self.s, s)-1))

    def _road_index(self, s):
        i = self.index(s)
        return i + int(s-self.s[i] > self.ds[i]*.5)

    def road(self, s):
        return self.roads[self._road_index(s)]

    def near_junction(self, s):
        # 정지선 대기 위치와 교차로를 벗어난 직후의 영상 지연 거리까지 포함한다.
        if any(0. <= line.s-s <= 4. for line in self.signals):
            return True
        return any(road.junction for road in
                   self.roads[self._road_index(s-2.5):self._road_index(s)+1])

    def project(self, x, y, hint=None, behind=6., ahead=20., yaw=None):
        """교차·중첩 구간에서 직전 진행 거리 부근을 우선한다."""
        lo, hi = (0, len(self.ds)) if hint is None else (
            self.index(hint-behind), self.index(hint+ahead)+1)
        rel = (x, y) - self.xy[lo:hi]
        t = self.tangent[lo:hi]
        u = np.clip(np.sum(rel*t, axis=1), 0., self.ds[lo:hi])
        err = rel - t*u[:, None]
        score = np.sum(err*err, axis=1)
        if yaw is not None:
            score += 4*(1 - t[:, 0]*math.cos(yaw) - t[:, 1]*math.sin(yaw))
        j = int(np.argmin(score))
        return (float(self.s[lo+j]+u[j]),
                float(err[j, 0]*t[j, 1] - err[j, 1]*t[j, 0]))

    def point(self, s, d=0.):
        s = min(self.length, max(0., s))
        i = self.index(s)
        f = (s-self.s[i])/self.ds[i]
        x, y, z = self.xyz[i]*(1-f) + self.xyz[i+1]*f
        tx, ty = self.tangent[i]
        return float(x+d*ty), float(y-d*tx), float(z)

    def ice_caution(self, s):
        return self.ice_zone is not None and self.ice_zone[0] <= s <= self.ice_zone[1]

    def speed(self, s, speed, normal_kmh):
        if not 0 < normal_kmh <= 50.4:
            raise ValueError('정상 속도 범위 오류')
        if self.length-s <= .8:
            return 0.
        i = self.index(s)
        j = self.index(s + .4*speed)
        limit2 = min(self.limit2[i:j+1].min(), self.limit2[j+1] + 3*max(
            0., self.s[j+1]-s-.4*speed))
        if self.ice_zone and s <= self.ice_zone[1]:
            settle, _, cap = self.ice_zone
            # 주의 구간 전에 정속에 도달하도록 기존 1.5m/s² 감속·0.4초 여유 적용.
            limit2 = min(limit2, cap**2+3*max(0., settle-s-.4*speed))
        return min(normal_kmh/3.6, math.sqrt(limit2))

    def path(self, s, speed, offset=None):
        start = max(0., s-.5)
        end = min(self.length, s+max(40., 4*speed))
        path = []
        for k in range(math.ceil(end-start)+1):
            u = min(end, start+k)
            p = self.point(u, offset(u) if offset else 0.)
            if path:
                a = path[-1]
                dist = math.dist(a, p)
                if dist < 1e-8:
                    continue
                if dist > 1.+1e-10:
                    n = math.ceil(dist)
                    for j in range(1, n):
                        path.append(tuple(x+(y-x)*j/n for x, y in zip(a, p)))
            path.append(p)
        return path
