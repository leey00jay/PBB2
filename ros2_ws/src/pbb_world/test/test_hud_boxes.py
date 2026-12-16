"""전방 HUD 인지 상자를 창·통신 없이 검사한다."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

hud = pytest.importorskip('pbb_world.hud')
from pp_interfaces.msg import Control, Obstacle, Perception, Planning, SensorHealth

CAM = json.loads((Path(__file__).resolve().parents[4] / 'config/sensors.json').read_text())['front_camera']
STAMP = 3_000_000_000


def vehicle(x=13.6, y=0., yaw=0.):
    obj = Obstacle(classification=Obstacle.VEHICLE)
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = x, y, 1.
    obj.pose.orientation.z, obj.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    obj.size_m.x, obj.size_m.y, obj.size_m.z = 4., 2., 2.
    return obj


def perception(*objects):
    msg = Perception()
    msg.header.stamp.sec = 8  # 조립 시각은 상자 관측 시각과 다르다.
    arr = msg.obstacles
    arr.valid, arr.header.frame_id, arr.header.stamp.sec = True, 'base_link', 3
    arr.obstacles = list(objects)
    return msg


def test_project_camera_mount_fov_and_rotation():
    # 가까운 면까지 10m, 초점거리 480px. 폭 2m는 96픽셀이다.
    assert hud.obstacle_rect(vehicle(), CAM) == pytest.approx((432, 255.6, 528, 351.6), abs=1)
    assert hud.obstacle_rect(vehicle(y=2.), CAM) == pytest.approx((336, 255.6, 445.7, 351.6), abs=1)
    assert hud.obstacle_rect(vehicle(yaw=math.pi/2), CAM) == pytest.approx(
        (392.7, 256.9, 567.3, 344.2), abs=1)
    assert hud.obstacle_rect(vehicle(), dict(CAM, fov_deg=60))[0] == pytest.approx(397, abs=1)
    assert hud.obstacle_rect(vehicle(3., -1.), CAM)[3] == 539
    assert hud.obstacle_rect(vehicle(y=-12.), CAM)[2] == 959


@pytest.mark.parametrize('x,y', [(-3., 0.), (5., 9.), (5., -9.), (40.01, 1.8), (4., math.nan),
                                 (75.01, 0.), (41., -3.5)])
def test_not_visible(x, y):
    assert hud.obstacle_rect(vehicle(x, y), CAM) is None


def test_early_oncoming_before_plan_and_only_in_ego_lane():
    obj = vehicle(75.)
    obj.velocity_mps.x = -4.
    arr = perception(obj).obstacles
    assert hud.obstacle_boxes(arr, STAMP, CAM, None)[0][0] == '차량'
    obj.velocity_valid = True
    assert hud.obstacle_boxes(arr, STAMP, CAM, None)[0][0] == '역주행'
    obj.pose.position.x, obj.pose.position.y = 70., -1.79
    assert hud.obstacle_boxes(arr, STAMP, CAM, Planning(reason='FOLLOW'))[0][0] == '역주행'
    obj.velocity_mps.x = -3.99
    assert hud.obstacle_boxes(arr, STAMP, CAM, None)[0][0] == '차량'
    obj.pose.position.y = -1.8
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)


def test_avoidance_keeps_only_same_fresh_track_and_return_does_not_relabel():
    state = hud.BoxState()
    obj = vehicle(65.)
    obj.track_id, obj.velocity_valid, obj.velocity_mps.x = 17, True, -9.
    arr = perception(obj).obstacles
    plan = Planning(reason='ONCOMING_AVOID')
    plan.header.stamp.sec = 3
    assert hud.obstacle_boxes(arr, STAMP, CAM, None, state=state)[0][0] == '역주행'
    obj.pose.position.x, obj.pose.position.y = 54., 3.5
    side = vehicle(41., 3.5)
    side.track_id, side.velocity_valid, side.velocity_mps.x = 18, True, -6.
    arr.obstacles.append(side)
    arr.header.stamp.nanosec = 100_000_000
    boxes = hud.obstacle_boxes(arr, STAMP, CAM, plan, state=state)
    assert boxes == [('역주행', hud.obstacle_rect(obj, CAM, tracked=True))]
    assert not hud.obstacle_boxes(arr, STAMP, CAM, plan)
    arr.header.stamp.nanosec = plan.header.stamp.nanosec = 300_000_001
    assert not hud.obstacle_boxes(arr, STAMP+300_000_001, CAM, plan, state=state)
    assert not state.log
    obj.pose.position.y = -1.
    plan.reason = 'RETURN_LANE'
    assert not hud.obstacle_boxes(arr, STAMP+300_000_001, CAM, plan, state=state)
    obj.pose.position.x = 34.
    assert hud.obstacle_boxes(arr, STAMP+300_000_001, CAM, plan, state=state)[0][0] == '차량'


def closing_car(track_id, x, y):
    car = vehicle(x, y)
    car.track_id, car.velocity_valid, car.velocity_mps.x = track_id, True, -8.
    return car


def avoidance_frame(state, ms, *cars, reason='WAIT_PASS', health='OK'):
    arr = perception(*cars).obstacles
    plan = Planning(reason=reason)
    plan.header.stamp.sec = 3
    plan.header.stamp.nanosec = arr.header.stamp.nanosec = ms * 1_000_000
    return hud.obstacle_boxes(arr, STAMP + ms * 1_000_000, CAM, plan, health, state)


@pytest.mark.parametrize('reason', ['ONCOMING_YIELD', 'ONCOMING_AVOID', 'WAIT_PASS'])
def test_only_frontal_observation_starts_red_and_nearer_side_car_cannot_steal_it(reason):
    state = hud.BoxState()
    side = closing_car(9, 20., 7.)
    assert avoidance_frame(state, 0, side, reason=reason) == [('차량', hud.obstacle_rect(side, CAM))]
    front = closing_car(8, 32., 1.7)
    assert avoidance_frame(state, 50, side, front, reason=reason)[0] == (
        '역주행', hud.obstacle_rect(front, CAM))
    target = closing_car(8, 30., 3.1)
    assert avoidance_frame(state, 150, side, target, reason=reason) == [
        ('역주행', hud.obstacle_rect(target, CAM)), ('차량', hud.obstacle_rect(side, CAM))]
    target.velocity_valid = False
    assert [label for label, _ in avoidance_frame(state, 200, side, target, reason=reason)] == [
        '차량', '차량']


def test_wait_pass_target_behind_and_spurious_approach_of_parked_vehicle():
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 6., 1.5))
    avoidance_frame(state, 100, closing_car(8, 4., 3.))
    side = closing_car(11, 20.13, 7.01)
    for ms, cars in [(200, [closing_car(8, -1., 3.), side]), (250, [side]), (600, [side])]:
        assert avoidance_frame(state, ms, *cars) == [('차량', hud.obstacle_rect(side, CAM))]


def test_disappeared_target_cannot_be_replaced_by_previously_distinct_car_or_ambiguous_pair():
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 25., 1.6), closing_car(9, 24., 3.4))
    side = closing_car(9, 23., 3.)
    assert avoidance_frame(state, 100, side)[0][0] == '차량'
    pair = [closing_car(10, 22., 2.), closing_car(11, 20., 3.)]
    assert [label for label, _ in avoidance_frame(state, 150, *pair)] == ['차량', '차량']


def test_unique_continuation_after_id_change_needs_valid_velocity_and_expires():
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 30., 1.5))
    obj = closing_car(12, 28., 2.5)
    obj.velocity_valid = False
    assert avoidance_frame(state, 100, obj)[0][0] == '차량'
    assert avoidance_frame(state, 200, closing_car(12, 26., 3.))[0][0] == '역주행'
    assert not avoidance_frame(state, 300)
    assert avoidance_frame(state, 500, closing_car(12, 21., 3.))[0][0] == '역주행'
    assert avoidance_frame(state, 851, closing_car(12, 16., 3.))[0][0] == '차량'


def test_failed_camera_clears_lateral_target_even_after_one_tick():
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 30., 1.5))
    assert not avoidance_frame(state, 50, closing_car(8, 29., 2.), health='FAILED')
    assert avoidance_frame(state, 100, closing_car(8, 28., 2.5))[0][0] == '차량'


@pytest.mark.parametrize('gap_ns,y', [(200_000_003, 1.4), (300_000_005, 2.4)])
@pytest.mark.parametrize('sign', [-1, 1])
def test_turn_after_missing_camera_updates_keeps_same_approaching_car(gap_ns, y, sign):
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 63., -0.7 * sign))
    # 10Hz 화면에서 한두 장 동안 대상이 빠져도 현재 보이는 옆 차에 넘기지 않는다.
    side = closing_car(9, 34., 6. * sign)
    for ms in range(100, gap_ns // 1_000_000, 100):
        assert avoidance_frame(state, ms, side)[0][0] == '차량'
    car = closing_car(8, 57., y * sign)
    arr = perception(side, car).obstacles
    plan = Planning(reason='ONCOMING_AVOID')
    plan.header.stamp.sec = 3
    plan.header.stamp.nanosec = arr.header.stamp.nanosec = gap_ns
    boxes = hud.obstacle_boxes(arr, STAMP + gap_ns + 50_000_000, CAM, plan, state=state)
    assert boxes == [('역주행', hud.obstacle_rect(car, CAM, tracked=True)),
                     ('차량', hud.obstacle_rect(side, CAM))]
    # 첫 재관측이 정면이었어도 다음 장에서는 40m 밖 측면에 있게 된다.
    car.pose.position.x, car.pose.position.y = 54., 3.5 * sign
    assert avoidance_frame(state, gap_ns // 1_000_000 + 100, car) == [
        ('역주행', hud.obstacle_rect(car, CAM, tracked=True))]


@pytest.mark.parametrize('track,x,y', [(9, 30., 2.5), (8, 30., 3.5), (8, 35., 2.5)])
def test_turn_gap_rejects_new_id_excess_lateral_jump_or_no_approach(track, x, y):
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 35., 0.))
    car = closing_car(track, x, y)
    assert avoidance_frame(state, 300, car) == [('차량', hud.obstacle_rect(car, CAM))]


def test_frame_type_and_validity():
    arr = perception(vehicle()).obstacles
    arr.valid = False
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)
    arr.valid, arr.header.frame_id = True, 'map'
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)
    arr.header.frame_id = 'base_link'
    arr.obstacles[0].classification = Obstacle.UNKNOWN
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)
    arr.obstacles[0].classification = Obstacle.VEHICLE
    arr.obstacles[0].size_m.x = 0.
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)


@pytest.mark.parametrize('sign', [-1, 1])
def test_use_obstacle_stamp(sign):
    arr = perception(vehicle(40.)).obstacles
    assert hud.obstacle_boxes(arr, STAMP+sign*200_000_000, CAM, None)
    assert not hud.obstacle_boxes(arr, STAMP+sign*200_000_001, CAM, None)


def pedestrian(x=30., y=0., height=1.3):
    obj = vehicle(x, y)
    obj.classification = Obstacle.PEDESTRIAN
    obj.size_m.x, obj.size_m.y, obj.size_m.z = 0.6, 0.5, height
    obj.pose.position.z = height / 2
    return obj


def test_vehicle_width_before_oncoming_and_limit():
    narrow, car = vehicle(6.), vehicle(25.)
    narrow.size_m.y, car.size_m.y = 0.749, 0.75
    for obj in (narrow, car):
        obj.velocity_valid, obj.velocity_mps.x = True, -8.
    plan = Planning(reason='ONCOMING_AVOID')
    plan.header.stamp.sec = 3
    arr = perception(narrow, car, *(vehicle(x) for x in (8., 10., 12., 14.))).obstacles
    boxes = hud.obstacle_boxes(arr, STAMP, CAM, plan)
    assert boxes[0] == ('역주행', hud.obstacle_rect(car, CAM))
    assert [rect for _, rect in boxes[1:]] == [hud.obstacle_rect(vehicle(x), CAM) for x in (8., 10., 12.)]
    assert len(arr.obstacles) == 6


def test_first_s5_pedestrian_without_velocity():
    # k5_a 인지 2506번의 첫 전방 보행자. 속도 추정과 무관하게 바로 표시한다.
    obj = pedestrian(25.377, -2.174, 1.438)
    obj.size_m.x, obj.size_m.y, obj.pose.position.z = 0.2, 0.15, 0.761
    obj.confidence = 0.1
    assert not obj.velocity_valid
    assert hud.obstacle_boxes(perception(obj).obstacles, STAMP, CAM, None) == [
        ('보행자', hud.obstacle_rect(obj, CAM))]


@pytest.mark.parametrize('x,y,height,width,base,valid,keep', [
    (24., 18., 0.8, 0.6, 0., False, True),
    (24., 18.01, 1.4, 0.5, 0., False, False),
    (20., 0., 0.799, 0.5, 0., False, False),
    (20., 3.1, 1.3, 0.601, 0., False, False),
    (20., 3.1, 1.3, 0.5, 0.1, True, True),
    (20., 3.1, 1.3, 0.5, -0.101, True, False),
    (20., 3.1, 1.299, 0.5, 0., True, False),
    (20., 3.1, 1.299, 0.5, 0., False, True),
])
def test_upright_and_range(x, y, height, width, base, valid, keep):
    obj = pedestrian(x, y, height)
    obj.size_m.y, obj.velocity_valid = width, valid
    obj.pose.position.z += base
    assert bool(hud.obstacle_boxes(perception(obj).obstacles, STAMP, CAM, None)) == keep


@pytest.mark.parametrize('speed,valid,keep', [
    (0.299, True, False), (0.3, True, True), (-4., True, True),
    (4.001, True, False), (1., False, False),
])
def test_moving_pedestrian_without_upright_shape(speed, valid, keep):
    obj = pedestrian(20., -3.1, height=0.8)
    obj.size_m.x = 0.7
    obj.velocity_valid, obj.velocity_mps.y = valid, speed
    assert bool(hud.obstacle_boxes(perception(obj).obstacles, STAMP, CAM, None)) == keep
    obj.size_m.z = 0.799
    assert not hud.obstacle_boxes(perception(obj).obstacles, STAMP, CAM, None)


@pytest.mark.parametrize('x,y,height,keep', [
    (29.3, -1.77, 1.22, True), (29.3, -3.01, 1.22, False),
    (35., 3., 0.8, True), (35., -3., 0.8, True), (35.01, 0., 1.22, False),
    (29.3, -1.77, 0.799, False),
])
def test_first_path_pedestrian_without_velocity_or_ground_contact(x, y, height, keep):
    # s12_c의 867번처럼 첫 상자 밑면이 지면보다 15cm 높다.
    obj = pedestrian(x, y, height)
    obj.size_m.x, obj.size_m.y = 0.30, 0.15
    obj.pose.position.z += 0.15
    assert not obj.velocity_valid
    plan = Planning(reason='OBSTACLE_BRAKE')
    plan.header.stamp.sec = 3
    boxes = hud.obstacle_boxes(perception(obj).obstacles, STAMP, CAM, plan)
    assert [name for name, _ in boxes] == (['보행자'] if keep else [])


@pytest.mark.parametrize('reason,emergency,delta,keep', [
    ('FOLLOW', False, 0, False),
    ('OBSTACLE_BRAKE', False, -200_000_000, True),
    ('OBSTACLE_BRAKE', False, -200_000_001, False),
    ('FOLLOW', True, 200_000_000, True),
    ('FOLLOW', True, 200_000_001, False),
])
def test_only_fresh_braking_relaxes_pedestrian_filter(reason, emergency, delta, keep):
    obj = pedestrian(29.3, -1.77, 1.22)
    obj.pose.position.z += 0.15
    assert not obj.velocity_valid
    arr = perception(obj).obstacles
    assert not hud.obstacle_boxes(arr, STAMP, CAM, None)
    plan = Planning(reason=reason, emergency_stop=emergency)
    plan.header.stamp.sec, plan.header.stamp.nanosec = divmod(STAMP + delta, 1_000_000_000)
    assert bool(hud.obstacle_boxes(arr, STAMP, CAM, plan)) == keep


def test_front_arrival_draws_once_with_90ms_limit(monkeypatch):
    node = hud.Hud.__new__(hud.Hud)
    node.front, node.draw, node.window_seen, node.quit = None, Mock(), False, False
    now = Mock(return_value=10.)
    monkeypatch.setattr(hud, 'time', NS(monotonic=now))
    msg = NS(data=bytes(3), width=1, height=1, header=NS(stamp=NS(sec=3, nanosec=0)))
    node.on_timer()
    node.draw.assert_called_once()
    node.draw.reset_mock()
    node.on_front(msg)
    node.draw.assert_called_once()
    assert node.front_stamp == STAMP
    msg.header.stamp.nanosec = 100_000_000
    now.return_value = 10.089999
    node.on_front(msg)
    node.on_timer()
    node.draw.assert_called_once()
    assert node.front_stamp == STAMP and node.front_received_wall == 10.
    now.return_value = 10.09
    node.on_front(msg)
    assert node.draw.call_count == 2 and node.front_stamp == STAMP+100_000_000
    now.return_value = 10.4
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda _: ord('q'))
    node.on_timer()
    assert node.draw.call_count == 2 and node.quit


def test_braking_single_missing_pedestrian_scan():
    node = hud.Hud.__new__(hud.Hud)
    node.perc, node.box_state = None, hud.BoxState()
    obj = pedestrian(29.3, -1.77, 1.22)
    obj.track_id = 867
    obj.pose.position.z += 0.15
    node.on_perception(perception(obj))
    lost = perception(vehicle())
    lost.obstacles.header.stamp.nanosec = 50_000_001
    node.on_perception(lost)
    plan = Planning(reason='OBSTACLE_BRAKE')
    plan.header.stamp.sec = 3

    def labels(health='OK', offset=50_000_001):
        return [name for name, _ in hud.obstacle_boxes(
            node.perc.obstacles, STAMP + offset, CAM, plan, health, node.box_state)]

    assert labels() == ['보행자', '차량']
    assert node.box_state.log[0]['obstacle_stamp'] == 3.
    assert len(lost.obstacles.obstacles) == 1
    assert labels('FAILED') == []
    assert labels(offset=200_000_001) == ['차량']
    plan.reason = 'FOLLOW'
    assert labels() == ['차량']
    plan.emergency_stop = True
    assert labels() == ['보행자', '차량']
    plan.header.stamp.sec = 2
    assert labels() == ['차량']
    plan.header.stamp.sec, plan.emergency_stop = 3, False
    plan.reason = 'OBSTACLE_BRAKE'
    again = perception()
    again.obstacles.header.stamp.nanosec = 100_000_002
    node.on_perception(again)
    assert not labels(offset=100_000_002)


def test_priority_and_oncoming():
    state = hud.BoxState()
    avoidance_frame(state, 0, closing_car(8, 30., 1.7))
    person, car = pedestrian(), closing_car(8, 28., 3.)
    plan = Planning(reason='ONCOMING_AVOID')
    plan.header.stamp.sec = 3
    arr = perception(*(vehicle(x) for x in (18., 14., 12., 10.)), person, car).obstacles
    arr.header.stamp.nanosec = 100_000_000
    boxes = hud.obstacle_boxes(arr, STAMP, CAM, plan, state=state)
    assert [text for text, _ in boxes] == ['역주행', '보행자', '차량', '차량']
    assert boxes[2][1] == hud.obstacle_rect(vehicle(10.), CAM)
    assert hud.obstacle_boxes(perception(car).obstacles, STAMP, CAM, None)[0][0] == '차량'
    car.velocity_valid = False
    assert hud.obstacle_boxes(perception(car).obstacles, STAMP, CAM, plan)[0][0] == '차량'
    car.velocity_valid = True
    plan.header.stamp.sec = 2
    assert hud.obstacle_boxes(perception(car).obstacles, STAMP, CAM, plan)[0][0] == '차량'


@pytest.mark.parametrize('text', ['보행자', '차량', '역주행'])
def test_korean_label_and_outline(text):
    img = np.zeros((540, 960, 3), np.uint8)
    hud.draw_boxes(img, [(text, (920, 250, 959, 350))])
    color = hud.BOX_COLORS[text]
    label = hud.label_image(text, color, 16)
    h, w = label.shape[:2]
    assert np.array_equal(img[248-h:248, -w:], label)
    assert np.max(label) > 200
    assert tuple(img[300, 920]) == color


def test_draw_only_on_front_copy(monkeypatch):
    node = hud.Hud.__new__(hud.Hud)
    node.box_state = hud.BoxState()
    node.window_seen, node.blink, node.speed, node.status = False, 0, 0., {'zone': 'S4'}
    node.front = np.zeros((540, 960, 3), np.uint8)
    node.cam, node.front_stamp, node.perc = CAM, STAMP, perception(vehicle())
    node.rear = node.plan = node.ctrl = None
    node.frames = Mock()
    monkeypatch.setattr(hud.cv2, 'imshow', lambda *args: None)
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda *args: -1)
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *args: 1)
    node.draw()
    assert not node.front.any()
    assert node.frames.save.call_args.args[0][200:370, 420:540].any()
    node.front_stamp += 200_000_001
    node.draw()
    assert not node.frames.save.call_args.args[0][200:370, 420:540].any()


@pytest.mark.parametrize('every', ['0', '2'])
def test_frame_log_camera_failure_and_no_slip_text(monkeypatch, tmp_path, capsys, every):
    monkeypatch.setenv('PBB_RUN_DIR', str(tmp_path))
    monkeypatch.setenv('PBB_HUD_SAVE_EVERY', every)
    shown = []
    monkeypatch.setattr(hud.cv2, 'imshow', lambda name, img: shown.append(img))
    monkeypatch.setattr(hud.cv2, 'waitKey', lambda *args: -1)
    monkeypatch.setattr(hud.cv2, 'getWindowProperty', lambda *args: 1)
    node = hud.Hud.__new__(hud.Hud)
    node.box_state = hud.BoxState()
    node.window_seen, node.blink, node.speed, node.status = False, 0, 0., {'zone': 'S4'}
    node.cam, node.frames, node.rear = CAM, hud.HudFrames(), None
    node.front = np.zeros((540, 960, 3), np.uint8)
    node.front_stamp, node.front_received_wall = STAMP, 1.25
    car = vehicle(70.)
    car.velocity_valid, car.velocity_mps.x = True, -8.
    node.perc = perception(car, pedestrian(15.))
    sensor = SensorHealth(sensor_name='front_camera')
    node.perc.sensors = [SensorHealth(sensor_name='rear_camera', status=SensorHealth.FAILED), sensor]
    node.plan = Planning(reason='FOLLOW')
    node.plan.header.stamp.sec = 3
    for status, reason in [(sensor.OK, 'slip_comp'), (sensor.FAILED, 'slip_recover'),
                           (sensor.STALE, 'tracking')]:
        sensor.status = status
        node.ctrl = Control(reason=reason)
        node.draw()
        assert not shown[-1][:80, 700:].any()
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r['frame'] for r in rows] == [1, 2, 3]
    assert [r['camera'] for r in rows] == ['OK', 'FAILED', 'STALE']
    assert all(r['front_stamp'] == r['plan_stamp'] == r['obstacle_stamp'] == 3.
               and r['reason'] == 'FOLLOW' and r['wall_time'] >= r['front_received_wall'] for r in rows)
    assert rows[0]['boxes'] == rows[2]['boxes'] == [
        {'name': '보행자', 'distance_m': 15.}, {'name': '역주행', 'distance_m': 70.}]
    assert rows[1]['boxes'] == [] and not shown[1][180:400].any()
    assert shown[0][180:400].any() and shown[2][180:400].any()
    saved = list((tmp_path/'hud_frames').glob('*.png'))
    if every == '2':
        assert len(saved) == 1 and int(saved[0].stem) == rows[1]['frame']
        assert np.array_equal(hud.cv2.imread(str(saved[0])), shown[1])
    else:
        assert not saved
