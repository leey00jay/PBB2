from .observations import seconds
from .maneuver import approach_speed


class Lights:
    def __init__(self):
        self.waiting = None
        self.passing = None
        self.green = None
        self.green_stamp = None

    def check(self, route, s, speed, light, now, limit, stopped=False):
        line = next((l for l in route.signals if -.3 <= l.s-s <= 50.), None)
        if not line:
            self.green = self.passing = None
            return None
        # 노랑에서 이미 통과를 결정한 경우에는 기존대로 유지한다.
        if self.passing == line.s and self.green != line.s:
            return None
        dist = line.s-s
        visible = (light.valid and light.relevant_to_ego
                   and str(light.signal_id) == line.signal_id
                   and -1e-6 <= now-seconds(light.header.stamp) <= .35)
        color = light.state if visible else 0
        too_close = dist < 3.2+.25*speed+speed**2/5
        committed = too_close or dist <= 3.2+1e-8
        if color == 3:
            self.waiting = None
            self.green = line.s
            self.green_stamp = seconds(light.header.stamp)
            if committed:
                self.passing = line.s
            return None
        # 초록에서 통과 중이면 소실만 무시한다. 경계를 넘는 틱에 소실된 경우도
        # 직전 초록이 유효할 때만 인정하고, 먼 곳에서 잃은 초록은 이어 쓰지 않는다.
        if (color == 0 and self.green == line.s
                and (self.passing == line.s or (committed and now-self.green_stamp <= .35))):
            self.passing = line.s
            return None
        self.green = self.passing = None
        if color == 2 and self.waiting != line.s and too_close:
            self.passing = line.s
            return None
        if color == 1 or color == 2:
            self.waiting = line.s
        elif self.waiting != line.s and dist > max(18., 3.2+speed**2/3+.3*speed):
            return None
        reason = {1: 'RED_LIGHT', 2: 'YELLOW_LIGHT'}.get(color, 'LIGHT_UNKNOWN')
        return reason, approach_speed(limit, dist, 3.2, stopped), line.point
