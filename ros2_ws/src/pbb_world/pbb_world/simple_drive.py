"""단순 경로 추종 (정답 위치 사용). 녹화 자차와 연출용 차(역주행차, 뒤차)만 쓴다.

자율주행 쪽(인지·판단·제어)과는 관계없다.
"""
import math


def carla_path_from_map(points):
    # map 점 -> CARLA (x, y)
    return [(p['x'], -p['y']) for p in points]


class PathFollower:
    def __init__(self, path_xy, wheelbase=2.9, max_steer_rad=1.22, lookahead_min=4.0):
        self.path = list(path_xy)
        self.wb = wheelbase
        self.max_steer = max_steer_rad
        self.la_min = lookahead_min
        self.i = 0
        self.integral = 0.0

    def progress_index(self, x, y):
        lo, hi = self.i, min(len(self.path), self.i + 60)
        best = min(range(lo, hi), key=lambda k: (self.path[k][0] - x) ** 2 + (self.path[k][1] - y) ** 2)
        self.i = best
        return best

    def remaining(self):
        return max(0, len(self.path) - 1 - self.i)

    def steer(self, x, y, yaw_deg, speed):
        """CARLA 좌표에서 pure pursuit. 반환: CARLA steer (-1..1)."""
        self.progress_index(x, y)
        la = max(self.la_min, 0.6 * speed + 2.0)
        yaw = math.radians(yaw_deg)
        tx, ty = self.path[-1]
        for k in range(self.i, len(self.path)):
            px, py = self.path[k]
            if math.hypot(px - x, py - y) >= la:
                tx, ty = px, py
                break
        dx, dy = tx - x, ty - y
        # CARLA: y 오른쪽. 차 기준 오른쪽이 +
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        angle = math.atan2(2 * self.wb * local_y, max(1e-3, local_x * local_x + local_y * local_y))
        return max(-1.0, min(1.0, angle / self.max_steer))

    def pedals(self, target, speed, dt=0.05):
        err = target - speed
        if target <= 0.05:
            self.integral = 0.0
            return 0.0, 1.0 if speed < 0.5 else min(1.0, 0.3 + 0.2 * speed)
        self.integral = max(-2.0, min(2.0, self.integral + err * dt))
        u = 0.35 * err + 0.08 * self.integral
        if u >= 0:
            return min(0.75, u + 0.1), 0.0
        return 0.0, min(1.0, -u * 0.8)
