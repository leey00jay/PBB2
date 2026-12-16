"""실제 창·CARLA·ROS 없이 빙판 위치, 영상 사본, 선택 저장을 검사한다."""
import io
import json
import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pbb_world.director import Director
from pbb_world.route_geometry import RouteTracker, load_route

hud = pytest.importorskip('pbb_world.hud')
CONFIG = Path(__file__).resolve().parents[4] / 'config'
CAM = json.loads((CONFIG / 'sensors.json').read_text())['front_camera']
AHEAD = (20., 0., 0., 5., 2., 0.)


def pose(x=0., y=0., yaw=0., z=0.):
    return NS(position=NS(x=x, y=y, z=z),
              orientation=NS(x=0., y=0., z=math.sin(yaw / 2), w=math.cos(yaw / 2)))


def test_floor_matches_spawned_transform_and_extents(monkeypatch):
    monkeypatch.setitem(sys.modules, 'carla', NS(Location=NS, Rotation=NS,
                                                Transform=lambda loc, rot: NS(location=loc, rotation=rot)))
    d = Director.__new__(Director)
    d.tr = RouteTracker(load_route(CONFIG / 'route.json')['points'])
    d.ice = json.loads((CONFIG / 'scenario.json').read_text())['S2_ice']
    d.world, d.actors, d.events = Mock(), [], io.StringIO()
    d._place_ice()
    bp, tf = d.world.spawn_actor.call_args.args
    attrs = dict(c.args for c in bp.set_attribute.call_args_list)
    assert d.ice_floor == pytest.approx((tf.location.x, -tf.location.y, -math.radians(tf.rotation.yaw),
                                        float(attrs['extent_x']) / 100, float(attrs['extent_y']) / 100,
                                        tf.location.z - .5))
    assert d.ice_floor[:5] == d.ice_geom
    assert d.ice_floor[5] == d.tr.point_at(d.ice['s_start'])[3]['z']


def test_front_and_rotated_map_frame():
    poly, label = hud.ice_polygon(AHEAD, pose(), CAM)
    assert label == (479, 330)
    assert set(map(tuple, poly)) == {(408, 330), (551, 330), (438, 304), (521, 304)}
    rotated = (7., 50., math.pi / 2, 5., 2., 1.25)
    other, anchor = hud.ice_polygon(rotated, pose(7, 30, math.pi / 2, 1.25), CAM)
    assert set(map(tuple, other)) == set(map(tuple, poly)) and anchor == label


@pytest.mark.parametrize('x,y', [(30, 0), (-45.01, 0), (0, 40)])
def test_behind_far_or_outside_view(x, y):
    assert hud.ice_polygon(AHEAD, pose(x, y), CAM) == (None, None)


def test_nearest_edge_at_60m_and_inside_near_plane_clipping():
    assert hud.ice_polygon(AHEAD, pose(-45), CAM)[0] is not None
    poly, label = hud.ice_polygon((0, 0, 0, 18, 4.7, 0), pose(), CAM)
    assert label is None and len(poly) >= 4
    assert (poly >= 0).all() and (poly[:, 0] < 960).all() and poly[:, 1].max() == 539
    assert 0 < cv2.contourArea(poly) < 960 * 270


def test_hud_uses_matching_pose_and_preserves_front(monkeypatch, tmp_path):
    monkeypatch.setenv('PBB_RUN_DIR', str(tmp_path))
    monkeypatch.setenv('PBB_HUD_SAVE_EVERY', '2')
    shown = []
    monkeypatch.setattr(cv2, 'imshow', lambda name, img: shown.append(img))
    monkeypatch.setattr(cv2, 'waitKey', lambda delay: -1)
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *a: 1)
    labels = []
    put = cv2.putText

    def text(img, title, *args):
        labels.append(title)
        return put(img, title, *args)

    monkeypatch.setattr(cv2, 'putText', text)
    node = hud.Hud.__new__(hud.Hud)
    node.cam, node.frames, node.poses = CAM, hud.HudFrames(), deque(maxlen=20)
    node.rear = node.ctrl = node.plan = node.perc = None
    node.window_seen, node.blink = True, 0
    node.on_status(NS(data=json.dumps({'ice_floor': AHEAD, 'zone': 'S2'})))
    raw = np.full((540, 960, 3), 50, np.uint8)
    header = NS(stamp=NS(sec=10, nanosec=0))
    node.front = None
    for ns, x in [(0, 0), (50000000, 35)]:
        node.on_odom(NS(header=NS(stamp=NS(sec=10, nanosec=ns)), pose=NS(pose=pose(x)),
                        twist=NS(twist=NS(linear=NS(x=0., y=0.)))))
    node.on_front(NS(data=raw.tobytes(), width=960, height=540, header=header))
    assert not (tmp_path / 'hud_frames').exists()
    assert labels.count('ICE') == 1
    np.testing.assert_allclose(shown[0][318, 450], np.array(hud.ICE) * .3 + 50 * .7, atol=1)
    assert np.array_equal(raw, node.front)
    node.draw()
    saved = list((tmp_path / 'hud_frames').glob('*.png'))
    assert len(saved) == 1 and np.array_equal(cv2.imread(str(saved[0])), shown[1])
    node.front_stamp += 500000000
    node.draw()
    assert labels.count('ICE') == 2 and np.all(shown[-1][318, 450] == 50)
    assert np.array_equal(raw, node.front)


@pytest.mark.parametrize('value', [None, '0', '-1', 'bad'])
def test_saving_disabled(monkeypatch, tmp_path, value):
    monkeypatch.setenv('PBB_RUN_DIR', str(tmp_path))
    if value is None:
        monkeypatch.delenv('PBB_HUD_SAVE_EVERY', raising=False)
    else:
        monkeypatch.setenv('PBB_HUD_SAVE_EVERY', value)
    hud.HudFrames().save(np.zeros((10, 10, 3), np.uint8))
    assert not (tmp_path / 'hud_frames').exists()


@pytest.mark.parametrize('mode', ['no_run_dir', 'mkdir', 'false', 'error'])
def test_save_failure_is_nonfatal(monkeypatch, tmp_path, mode):
    monkeypatch.setenv('PBB_HUD_SAVE_EVERY', '1')
    monkeypatch.setenv('PBB_RUN_DIR', str(tmp_path))
    if mode == 'no_run_dir':
        monkeypatch.delenv('PBB_RUN_DIR')
    if mode == 'mkdir':
        (tmp_path / 'hud_frames').write_text('keep')
    write = Mock(return_value=False)
    if mode == 'error':
        write.side_effect = cv2.error('failed')
    monkeypatch.setattr(cv2, 'imwrite', write)
    frames = hud.HudFrames()
    for _ in range(3):
        frames.save(np.zeros((10, 10, 3), np.uint8))
    assert write.call_count == (1 if mode in ('false', 'error') else 0)
