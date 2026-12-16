"""경로 진행 거리(s)와 경로 중심 오차 계산. 앞쪽 일부 구간에서만 찾아 시작·끝이 섞이지 않게 한다."""
import json
import math
from pathlib import Path


def load_route(path='config/route.json'):
    return json.loads(Path(path).read_text())


class RouteTracker:
    def __init__(self, points, window_back=5, window_ahead=40):
        self.pts = [(p['x'], p['y']) for p in points]
        self.s = [p['s'] for p in points]
        self.yaw = [p['yaw'] for p in points]
        self.raw = points
        self.index = 0
        self.back = window_back
        self.ahead = window_ahead

    @property
    def length(self):
        return self.s[-1]

    def reset_to_s(self, s):
        self.index = self.index_at(s)

    def index_at(self, s):
        # s에 가장 가까운 점 번호 (1m 간격이라 단순 계산 후 보정)
        i = max(0, min(len(self.s) - 1, int(round(s))))
        while i > 0 and self.s[i] > s:
            i -= 1
        while i < len(self.s) - 1 and self.s[i + 1] <= s:
            i += 1
        return i

    def point_at(self, s):
        """s 위치의 map 점 (x, y, yaw, 원래 점 정보)."""
        i = self.index_at(s)
        j = min(i + 1, len(self.s) - 1)
        if j == i:
            return self.pts[i][0], self.pts[i][1], self.yaw[i], self.raw[i]
        t = max(0.0, min(1.0, (s - self.s[i]) / (self.s[j] - self.s[i])))
        x = self.pts[i][0] + t * (self.pts[j][0] - self.pts[i][0])
        y = self.pts[i][1] + t * (self.pts[j][1] - self.pts[i][1])
        dyaw = math.atan2(math.sin(self.yaw[j] - self.yaw[i]), math.cos(self.yaw[j] - self.yaw[i]))
        return x, y, self.yaw[i] + t * dyaw, self.raw[i]

    def locate(self, x, y):
        """(s, 부호 있는 중심 오차: 왼쪽 +) 반환. 진행도는 앞쪽 창 안에서만 찾음."""
        best = None
        lo = max(0, self.index - self.back)
        hi = min(len(self.pts) - 1, self.index + self.ahead)
        for i in range(lo, hi):
            ax, ay = self.pts[i]
            bx, by = self.pts[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 1e-9:
                continue
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0]:
                side = dx * (y - ay) - dy * (x - ax)
                best = (d, i, self.s[i] + t * (self.s[i + 1] - self.s[i]), math.copysign(d, side))
        if best is None:
            return self.s[self.index], 0.0
        self.index = best[1]
        return best[2], best[3]
