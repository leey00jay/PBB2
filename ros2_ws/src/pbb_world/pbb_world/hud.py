"""화면 창: 전방 영상 + 인지 차선 선 + 왼쪽 위 글씨 + 오른쪽 아래 작은 후방 영상. Q로 종료.

구독만 한다(화면 전용). /scenario/status 는 화면에만 쓴다.
"""
import json
import math
import os
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from PIL import ImageFont
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from pp_interfaces.msg import Perception, Planning, Control, Obstacle

from .convert import base_to_map_points, map_to_base_points

LIGHT = {0: 'UNKNOWN', 1: 'RED', 2: 'YELLOW', 3: 'GREEN'}
HEALTH = {0: '?', 1: 'OK', 2: 'STALE', 3: 'FAILED'}
WHITE = (255, 255, 255)
ICE = (255, 210, 130)  # BGR
BOX_COLORS = {'보행자': (45, 225, 255), '차량': (255, 220, 70), '역주행': (88, 88, 255)}


@lru_cache(maxsize=8)
def label_image(text, color, size):
    """한글 글꼴을 한 번만 래스터화해 작은 BGR 표지로 보관한다."""
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size, index=1)
    mask = font.getmask(text, mode='L')
    alpha = np.asarray(mask, np.float32).reshape(mask.size[1], mask.size[0], 1) / 255.
    ink = np.full((mask.size[1]+12, mask.size[0]+20, 3), (22, 22, 22), np.uint8)
    ink[6:-6, 10:-10] = 22 + alpha * (np.array(color) - 22)
    return ink


def to_bgr(msg):
    img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
    return img


def draw_signal(img, ctrl, bright):
    if ctrl is None:
        return
    y = img.shape[0] - 20
    if ctrl.hazard_lights:
        color = (0, 165, 255) if bright else (0, 95, 150)
        cv2.putText(img, 'HAZARD', (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 0, 0), 6)
        cv2.putText(img, 'HAZARD', (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1., color, 3)
    elif ctrl.turn_signal in (Control.TURN_LEFT, Control.TURN_RIGHT):
        a, b = (100, y-10), (28, y-10)
        if ctrl.turn_signal == Control.TURN_RIGHT:
            a, b = b, a
        color = (70, 255, 100) if bright else (40, 135, 60)
        cv2.arrowedLine(img, a, b, (0, 0, 0), 14, cv2.LINE_AA, tipLength=.34)
        cv2.arrowedLine(img, a, b, color, 8, cv2.LINE_AA, tipLength=.34)


def window_closed():
    try:
        return cv2.getWindowProperty('PBB demo', cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def project(points, cam):
    """base_link 점들 -> 전방 영상 픽셀. 카메라 앞에 있는 점만."""
    out = []
    f = cam['width'] / (2 * math.tan(math.radians(cam['fov_deg']) / 2))
    for p in points:
        zo = p.x - cam['x_m']
        if zo < 1.0:
            continue
        xo = -(p.y - cam.get('y_m', 0.0))
        yo = -(p.z - cam['z_m'])
        out.append((int(f * xo / zo + cam['width'] / 2), int(f * yo / zo + cam['height'] / 2)))
    return out


def ice_polygon(floor, pose, cam):
    """마찰 상자의 노면 사각형을 영상 안으로 자른다. 첫 변이 진입 쪽이다."""
    bx, by, yaw, hx, hy, z = floor
    p, q = pose.position, pose.orientation
    u, v = map_to_base_points([(p.x, p.y)], bx, by, yaw)[0]
    if math.hypot(max(abs(u) - hx, 0), max(abs(v) - hy, 0)) > 60:
        return None, None
    xy = base_to_map_points([(-hx, hy), (-hx, -hy), (hx, -hy), (hx, hy)], bx, by, yaw)
    delta = np.column_stack((xy, np.full(4, z))) - (p.x, p.y, p.z)
    # odometry의 단위 쿼터니언으로 역회전한다. 제동 때 카메라 기울기도 반영한다.
    axis = np.array([-q.x, -q.y, -q.z])
    t = 2 * np.cross(axis, delta)
    points = delta + q.w * t + np.cross(axis, t)
    if not np.isfinite(points).all():
        return None, None

    near = math.nextafter(cam['x_m'] + 1.0, math.inf)  # project의 1m 경계에서 반올림으로 빠지지 않게 한다.
    w, h = cam['width'], cam['height']
    polygon, label = [], None
    for i, a in enumerate(points):
        b = points[(i + 1) % 4]
        if a[0] < near and b[0] < near:
            continue
        if (a[0] < near) != (b[0] < near):
            cut = a + (b - a) * ((near - a[0]) / (b[0] - a[0]))
            cut[0] = near
            if a[0] < near:
                a = cut
            else:
                b = cut
        edge = project([SimpleNamespace(x=x, y=y, z=z) for x, y, z in (a, b)], cam)
        polygon.extend(edge)
        if i == 0:
            visible, left, right = cv2.clipLine((0, 0, w, h), *edge)
            if visible:
                label = ((left[0] + right[0]) // 2, (left[1] + right[1]) // 2)
    if len(polygon) < 3:
        return None, None
    screen = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    hull = cv2.convexHull(np.float32(polygon))
    if len(hull) < 3:
        return None, None
    area, clipped = cv2.intersectConvexConvex(hull, screen)
    if area < 1:
        return None, None
    return np.rint(clipped).astype(np.int32).reshape(-1, 2), label


def draw_ice(img, floor, pose, cam):
    polygon, label = ice_polygon(floor, pose, cam)
    if polygon is None:
        return
    overlay = img.copy()
    cv2.fillConvexPoly(overlay, polygon, ICE)
    cv2.addWeighted(overlay, .3, img, .7, 0, dst=img)
    cv2.polylines(img, [polygon], True, ICE, 1, cv2.LINE_AA)
    if label is not None:
        x, y = label
        pos = (max(2, min(x - 14, img.shape[1] - 34)), max(18, y - 6))
        cv2.putText(img, 'ICE', pos, cv2.FONT_HERSHEY_SIMPLEX, .55, ICE, 2, cv2.LINE_AA)


def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def obstacle_rect(obj, cam, *, tracked=False):
    """수평 전방 카메라. 인지 상자의 밑면을 근평면에서 자른 뒤 위아래 꼭짓점을 투영한다."""
    p, q, size = obj.pose.position, obj.pose.orientation, obj.size_m
    if not all(map(math.isfinite, (p.x, p.y, p.z, q.z, q.w, size.x, size.y, size.z))):
        return None
    limit = 75 if obj.classification == Obstacle.VEHICLE and (abs(p.y) < 1.8 or tracked) else 40
    if min(size.x, size.y, size.z) <= 0 or p.x <= cam['x_m'] or math.hypot(p.x, p.y) > limit:
        return None
    dx, dy, dz = size.x / 2, size.y / 2, size.z / 2
    yaw = 2 * math.atan2(q.z, q.w)  # 인지는 수직축 회전만 발행한다.
    corners = base_to_map_points([(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)], p.x, p.y, yaw)
    near = math.nextafter(cam['x_m'] + 1., math.inf)
    clipped = []
    for i, (x, y) in enumerate(corners):
        prev_x, prev_y = corners[i-1]
        if (prev_x < near) != (x < near):
            clipped.append((near, prev_y + (y-prev_y) * (near-prev_x) / (x-prev_x)))
        if x >= near:
            clipped.append((x, y))
    points = project((SimpleNamespace(x=x, y=y, z=z) for x, y in clipped
                      for z in (p.z-dz, p.z+dz)), cam)
    if not points:
        return None
    u, v = zip(*points)
    left, top = max(0, min(u)), max(0, min(v))
    right, bottom = min(cam['width']-1, max(u)), min(cam['height']-1, max(v))
    if left < right and top < bottom:
        return left, top, right, bottom


def path_pedestrian(obj):
    p = obj.pose.position
    return obj.classification == Obstacle.PEDESTRIAN and 0 <= p.x <= 35 and abs(p.y) <= 3


def display_candidate(obj, braking=False):
    """급정거 때만 경로 앞 보행자의 움직임·직립 조건을 생략한다."""
    size = obj.size_m
    if obj.classification == Obstacle.VEHICLE:
        return size.y >= 0.75
    if obj.classification != Obstacle.PEDESTRIAN:
        return False
    p, v = obj.pose.position, obj.velocity_mps
    if braking and path_pedestrian(obj):
        return size.z >= 0.8
    moving = obj.velocity_valid and 0.3 <= math.hypot(v.x, v.y) <= 4.0
    upright = (max(size.x, size.y) <= 0.6
               and abs(p.z - size.z / 2) <= 0.1
               and (not obj.velocity_valid or size.z >= 1.3))
    return math.hypot(p.x, p.y) <= 30 and size.z >= 0.8 and (moving or upright)


def camera_health(perc):
    if perc is not None:
        for sensor in perc.sensors:
            if sensor.sensor_name == 'front_camera':
                return HEALTH.get(sensor.status, '?')
    return '-'


def approaching(obj):
    return obj.velocity_valid and obj.velocity_mps.x <= -4


class BoxState:
    """화면 전용. 정면에서 확인한 차량과 직전 장애물 관측 한 장을 기억한다."""
    def __init__(self):
        self.track_id = None
        self.other_ids = set()
        self.seen = 0
        self.x = self.y = 0.
        self.previous = None
        self.log = []

    def continuous(self, obj, stamp):
        # 떨어진 관측을 이을 때는 위치로도 접근을 확인한다. 번호가 바뀌면
        # 차체 중심 오차와 자차 조향을 허용하되 옆 차로까지 넓히지 않는다.
        dt = (stamp - self.seen) / 1e9
        dx, dy = self.x - obj.pose.position.x, abs(self.y - obj.pose.position.y)
        min_dx = -2 if dt <= 0.2 else 4 * dt
        # 회피 조향 중에는 같은 차량도 자차 기준으로 한 차로 폭만큼 움직일 수 있다.
        max_dy = 1 + 8 * dt
        if obj.track_id != self.track_id:
            max_dy = min(1.8, max_dy)
        return min_dx <= dx <= 2 + 30 * dt and dy <= max_dy

    def same_track(self, obj, stamp):
        return obj.track_id == self.track_id and (
            stamp - self.seen <= 200_000_000 or self.continuous(obj, stamp))

    def oncoming(self, visible, array, stamp, avoiding):
        cars = [obj for _, obj, _ in visible if obj.classification == Obstacle.VEHICLE]
        if not avoiding or self.track_id is None:
            # 판단이 나오기 전이라도 정면 첫 관측부터 알린다.
            target = next((o for o in cars if abs(o.pose.position.y) < 1.8 and approaching(o)), None)
        elif any(o.track_id == self.track_id and o.classification == Obstacle.VEHICLE
                 for o in array.obstacles):
            # 원래 차가 가려지거나 화면 밖으로 나가도 옆 차로 넘기지 않는다.
            target = next((o for o in cars if self.same_track(o, stamp)), None)
        else:
            # 직전에 별개로 보인 차는 원래 차의 위치로 들어와도 제외한다.
            nearby = [o for o in cars if o.track_id and o.track_id not in self.other_ids
                      and self.continuous(o, stamp)]
            target = nearby[0] if len(nearby) == 1 else None
        if target is None or (target.velocity_valid and not approaching(target)):
            return None
        # 번호 변경 직후 속도 추정 중에는 위치만 이어 두고 일반 차량으로 그린다.
        if target.track_id:
            self.track_id, self.seen = target.track_id, stamp
            self.x, self.y = target.pose.position.x, target.pose.position.y
            self.other_ids = {o.track_id for o in cars if o is not target}
        return target if approaching(target) else None


def obstacle_boxes(array, front_stamp, cam, plan, health='-', state=None):
    if state is None:
        state = BoxState()
    state.log = []
    if health == 'FAILED' or array.header.frame_id != 'base_link':
        state.track_id = None
        return []
    stamp = stamp_ns(array)
    if not array.valid or abs(stamp - front_stamp) > 200_000_000:
        # 관측이 없거나 영상이 늦은 틱은 그리지도, 추적 시각을 갱신하지도 않는다.
        return []
    fresh_plan = plan is not None and abs(stamp_ns(plan) - front_stamp) <= 200_000_000
    reason = plan.reason if fresh_plan else ''
    braking = fresh_plan and (reason == 'OBSTACLE_BRAKE' or plan.emergency_stop)
    avoiding = reason in ('ONCOMING_YIELD', 'ONCOMING_AVOID', 'WAIT_PASS')
    # 10Hz 화면 세 장과 인지 한 틱까지 기억한다. 0.2초를 넘으면 같은 번호도
    # 실제 접근 변위가 있어야 하며 항상 현재 관측만 그린다.
    if reason == 'RETURN_LANE' or not 0 <= stamp - state.seen <= 350_000_000:
        state.track_id = None
    visible = []
    for obj in array.obstacles:
        if not display_candidate(obj, braking):
            continue
        p = obj.pose.position
        distance = math.hypot(p.x, p.y)
        # 복귀 조향 중에는 자차의 전방 축이 건너편 차로를 가리킬 수 있다.
        if reason == 'RETURN_LANE' and distance > 40:
            continue
        # 비키는 동안 같은 차가 화면 옆으로 이동해도 다른 차의 거리 제한은 늘리지 않는다.
        tracked = avoiding and state.same_track(obj, stamp) and approaching(obj)
        rect = obstacle_rect(obj, cam, tracked=tracked)
        if rect is not None:
            visible.append((distance, obj, rect))
    # 20Hz 인지에서 첫 검출 직후 한 틱 빠지면 10Hz 화면이 제동 대상 자체를 놓친다.
    # 직전 틱에 실제로 검출된 경로 앞 보행자만 보완하고 관측 시각도 따로 남긴다.
    previous = state.previous
    carried = None
    if (braking and previous is not None
            and 0 < stamp - stamp_ns(previous) <= 51_000_000
            and abs(stamp_ns(previous) - front_stamp) <= 200_000_000
            and not any(path_pedestrian(obj) for obj in array.obstacles)):
        for obj in previous.obstacles:
            if (not path_pedestrian(obj) or not display_candidate(obj, braking)
                    or any(o.track_id == obj.track_id for o in array.obstacles)):
                continue
            rect = obstacle_rect(obj, cam)
            if rect is not None:
                p = obj.pose.position
                carried = rect
                visible.append((math.hypot(p.x, p.y), obj, rect))
                break
    visible.sort(key=lambda item: item[0])
    result = []
    target = None if reason == 'RETURN_LANE' else state.oncoming(visible, array, stamp, avoiding)
    for distance, obj, rect in visible:
        if obj.classification == Obstacle.PEDESTRIAN:
            text = '보행자'
        elif obj is target:
            text = '역주행'
        else:
            text = '차량'
        result.append((text, rect, distance))
    # 가까운 순서를 유지하되 보행자와 역주행 차가 일반 차량에 밀리지 않게 한다.
    chosen = sorted(result, key=lambda item: item[0] == '차량')[:4]
    for text, rect, distance in chosen:
        entry = dict(name=text, distance_m=round(distance, 2))
        if rect is carried:
            entry['obstacle_stamp'] = stamp_ns(previous) / 1e9
        state.log.append(entry)
    return [(text, rect) for text, rect, _ in chosen]


def draw_boxes(img, boxes):
    for text, (x, y, right, bottom) in reversed(boxes):
        color = BOX_COLORS[text]
        cv2.rectangle(img, (x, y), (right, bottom), (22, 22, 22), 4, cv2.LINE_AA)
        cv2.rectangle(img, (x, y), (right, bottom), color, 2, cv2.LINE_AA)
    labels = []
    for text, (x, y, right, bottom) in boxes:
        label = label_image(text, BOX_COLORS[text], 16)
        h, w = label.shape[:2]
        u = max(0, min((x+right-w)//2, img.shape[1]-w))
        for v in (y-h-2, bottom+2, y+2):
            if 0 <= v <= img.shape[0]-h and all(
                    u+w <= a or a+c <= u or v+h <= b or b+d <= v for a, b, c, d in labels):
                labels.append((u, v, w, h))
                img[v:v+h, u:u+w] = label
                break


class HudFrames:
    """확인용 PNG 저장. 경로가 없거나 문제가 생기면 저장만 끈다."""
    def __init__(self):
        run_dir = os.environ.get('PBB_RUN_DIR')
        self.folder = Path(run_dir) / 'hud_frames' if run_dir else None
        try:
            self.every = int(os.environ.get('PBB_HUD_SAVE_EVERY', '0'))
        except ValueError:
            self.every = 0
        self.count = 0

    def save(self, img):
        self.count += 1
        if self.every <= 0 or self.folder is None:
            return
        if self.count % self.every:
            return
        try:
            self.folder.mkdir(exist_ok=True)
            if not cv2.imwrite(str(self.folder / f'{self.count:08d}.png'), img):
                raise OSError('PNG 저장 실패')
        except (OSError, cv2.error) as exc:
            self.every = 0
            print(f'HUD 그림 저장을 중단합니다. {exc}', flush=True)

    def log(self, shown, front_stamp, received, plan, obstacles, health, boxes):
        """launcher가 stdout을 hud.log에 저장한다. wall_time은 telemetry.csv와 같은 단조 시계다."""
        row = dict(frame=self.count, wall_time=round(shown, 6),
                   front_stamp=front_stamp / 1e9 if front_stamp is not None else None,
                   front_received_wall=received,
                   reason=plan.reason if plan is not None else 'no plan',
                   plan_stamp=stamp_ns(plan) / 1e9 if hasattr(plan, 'header') else None,
                   obstacle_stamp=stamp_ns(obstacles) / 1e9 if obstacles is not None else None,
                   camera=health, boxes=boxes)
        print(json.dumps(row, ensure_ascii=False, separators=(',', ':')), flush=True)


class Hud(Node):
    def __init__(self):
        super().__init__('pbb_hud')
        project_dir = Path(os.environ.get('PBB_PROJECT_DIR', os.getcwd()))
        self.cam = json.loads((project_dir / 'config/sensors.json').read_text())['front_camera']
        self.front = self.rear = None
        self.poses = deque(maxlen=20)
        self.frames = HudFrames()
        self.box_state = BoxState()
        self.perc = self.plan = self.ctrl = None
        self.speed = 0.0
        self.status = {}
        self.create_subscription(Image, '/sensors/front/image_raw', self.on_front, qos_profile_sensor_data)
        self.create_subscription(Image, '/sensors/rear/image_raw', self.on_rear, qos_profile_sensor_data)
        self.create_subscription(Perception, '/perception', self.on_perception, 10)
        self.create_subscription(Planning, '/planning', lambda m: setattr(self, 'plan', m), 10)
        self.create_subscription(Control, '/control', lambda m: setattr(self, 'ctrl', m), 10)
        self.create_subscription(Odometry, '/localization/odometry', self.on_odom, 10)
        self.create_subscription(String, '/scenario/status', self.on_status, 10)
        self.quit = False
        self.window_seen = False
        self.blink = 0
        cv2.namedWindow('PBB demo', cv2.WINDOW_NORMAL)
        width = self.declare_parameter('window_width', 960).value
        height = self.declare_parameter('window_height', 540).value
        x = self.declare_parameter('window_x', 0).value
        y = self.declare_parameter('window_y', 0).value
        try:
            cv2.resizeWindow('PBB demo', width, height)
            cv2.moveWindow('PBB demo', x, y)
        except cv2.error:
            self.get_logger().warning('창 위치를 바꿀 수 없어 기본 위치로 표시합니다.')
        self.timer = self.create_timer(0.1, self.on_timer, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_timer(self):
        if self.front is None:
            self.draw()
        elif time.monotonic() >= self.front_received_wall + 0.2:
            # 영상이 끊겨도 종료 입력은 처리하되 이전 영상에 새 인지 결과를 덧그리지 않는다.
            if (self.window_seen and window_closed()) or (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q'), 27):
                self.quit = True

    def on_front(self, m):
        received = time.monotonic()
        if self.front is not None and received < self.front_received_wall + 0.09:
            return
        self.front_received_wall = received
        self.front = to_bgr(m)
        self.front_stamp = stamp_ns(m)
        self.draw()

    def on_rear(self, m):
        self.rear = to_bgr(m)

    def on_perception(self, m):
        last = self.perc
        self.box_state.previous = None
        if (last is not None and last.obstacles.valid and last.obstacles.header.frame_id == 'base_link'
                and camera_health(last) != 'FAILED'):
            self.box_state.previous = last.obstacles
        self.perc = m

    def on_odom(self, m):
        v = m.twist.twist.linear
        self.speed = math.hypot(v.x, v.y)
        self.poses.append((stamp_ns(m), m.pose.pose))

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except json.JSONDecodeError:
            pass

    def draw(self):
        # imshow가 닫힌 창을 다시 만들기 전에 확인한다.
        if self.window_seen and window_closed():
            self.quit = True
            return
        if self.front is None:
            img = np.zeros((540, 960, 3), np.uint8)
            cv2.putText(img, 'waiting for camera...', (16, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)
        else:
            img = self.front.copy()
            floor = self.status.get('ice_floor')
            if floor and self.poses:
                stamp, pose = min(self.poses, key=lambda item: abs(item[0] - self.front_stamp))
                if abs(stamp - self.front_stamp) <= 100_000_000:
                    draw_ice(img, floor, pose, self.cam)
        h, w = img.shape[:2]
        # 인지 차선 선
        if self.perc is not None and self.perc.lane.valid:
            pts = project(self.perc.lane.centerline, self.cam)
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 0), 3)
        obstacles = getattr(self.perc, 'obstacles', None)
        cam = camera_health(self.perc)
        box_log = []
        if self.front is not None and obstacles is not None:
            draw_boxes(img, obstacle_boxes(obstacles, self.front_stamp, self.cam, self.plan, cam, self.box_state))
            box_log = self.box_state.log
        # 글씨 (왼쪽 위)
        zone = self.status.get('zone', '')
        title = {'S1': 'S1 rain/night', 'S2': 'S2 black ice', 'S3': 'S3 wrong-way car',
                 'S5': 'S5 pedestrian', 'S4': 'S4 camera dirt'}.get(zone, '-')
        if zone == 'S2' and self.status.get('ice_inside'):
            title = 'S2 on ice'
        reason = self.plan.reason if self.plan is not None else 'no plan'
        target = self.plan.target_speed_mps * 3.6 if self.plan is not None else 0.0
        src = self.plan.path_source if self.plan is not None else '-'
        light = '-'
        if self.perc is not None and self.perc.traffic_light.valid:
            tl = self.perc.traffic_light
            light = f'{LIGHT.get(tl.state, "?")} ({tl.source})'
        lines = [f'zone: {title}',
                 f'state: {reason}',
                 f'speed: {self.speed * 3.6:4.1f} / {target:4.1f} km/h',
                 f'light: {light}   path: {src}   camera: {cam}']
        normal = self.status.get('normal_friction')
        if normal is not None:
            value = normal
            suffix = ''
            if self.status.get('ice_inside'):
                value = self.status['ice_friction']
                if normal > 0:
                    suffix = f' ({value / normal:.0%} of normal)'
            lines.append(f'road friction: {value:.2f}{suffix}')
        for i, text in enumerate(lines):
            y = 30 + 30 * i
            cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
        # 경적과 방향지시등·비상등 표시
        self.blink = (self.blink + 1) % 10
        draw_signal(img, self.ctrl, self.blink < 5)
        horn = (self.ctrl is not None and self.ctrl.horn)
        if horn:
            cv2.putText(img, 'HORN', (190, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        # 오른쪽 아래 후방 영상
        if self.rear is not None:
            small = cv2.resize(self.rear, (w // 4, h // 4))
            sh, sw = small.shape[:2]
            img[h - sh - 10:h - 10, w - sw - 10:w - 10] = small
            cv2.rectangle(img, (w - sw - 10, h - sh - 10), (w - 10, h - 10), WHITE, 1)
            cv2.putText(img, 'rear', (w - sw - 6, h - sh - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
        cv2.imshow('PBB demo', img)
        key = cv2.waitKey(1) & 0xFF
        if self.front is not None:
            # 먼저 표시하고 저장한다. PNG 압축 시간은 화면 지연에 포함하지 않는다.
            shown = time.monotonic()
            self.frames.save(img)
            self.frames.log(shown, getattr(self, 'front_stamp', None), getattr(self, 'front_received_wall', None),
                            self.plan, obstacles, cam, box_log)
        if key in (ord('q'), ord('Q'), 27):
            self.quit = True
        if not self.window_seen:
            # 처음의 0은 아직 표시 중일 수 있고 -1은 backend 미지원일 수 있다.
            try:
                self.window_seen = cv2.getWindowProperty('PBB demo', cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = Hud()
    try:
        while rclpy.ok() and not node.quit:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
