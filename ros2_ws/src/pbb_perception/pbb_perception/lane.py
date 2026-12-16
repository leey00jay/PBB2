import importlib.util
import sys
import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module


def empty_lane(stamp):
    return dict(stamp=stamp, source='camera', valid=False, confidence=0.,
                width_m=0., centerline=[])


class LaneDetector:
    def __init__(self, root, camera):
        team = root / 'teammate'
        self.paint = load(team / 'perception/lane_viewer.py').PaintDetector()
        self.planner = load(team / 'decision/lane_planner.py').LanePlanner()
        self.projection = load(team / 'decision/camera_projection.py').CameraProjection(camera)
        self.last_pair = -float('inf')

    def detect(self, image, stamp):
        if stamp - self.last_pair > .8:
            self.planner.previous_width.clear()
            self.planner.previous_path = None
        segments, _ = self.paint.detect(image)
        plan = self.planner.plan(segments)
        # 양쪽 경계를 함께 본 행에서만 새 폭을 인정한다.
        fits = [self.planner.fit_lane(s) for s in segments]
        points, widths = [], []
        pairs = 0
        for u, v in reversed(plan['path']):
            point = self.projection.pixel_to_ground(u, v)
            px = self.planner.previous_width[int(v)]
            width = px * self.projection.camera_z / (v - self.projection.cy)
            if point is None or not 2.5 <= width <= 4.6 or abs(point[1]) > 2:
                continue
            pairs += int(all(f is not None and f[1] <= v <= f[2] for f in fits))
            widths.append(width)
            points.append(point)
        n = len(points)
        if n < 5 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            return empty_lane(stamp)
        if pairs >= 5:
            self.last_pair = stamp
        width = float(np.median(widths))
        score = (.45 + .55 * pairs/n) * min(1, n/12) * (1 - abs(width-3.5)/2)
        return dict(stamp=stamp, source='camera', valid=True, confidence=score,
                    width_m=width, centerline=points)
