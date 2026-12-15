import math
import numpy as np


class CameraProjection:

    def __init__(self, config):

        self.width = config["width"]
        self.height = config["height"]

        self.camera_x = config["x_m"]
        self.camera_z = config["z_m"]

        self.pitch = math.radians(
            config["pitch_deg"]
        )

        fov = math.radians(config["fov_deg"])

        self.fx = self.width / (
            2.0 * math.tan(fov / 2.0)
        )

        self.fy = self.fx

        self.cx = self.width / 2.0
        self.cy = self.height / 2.0

    def pixel_to_ground(self, u, v):

        right = (u - self.cx) / self.fx
        down = (v - self.cy) / self.fy

        forward = (
            math.cos(self.pitch)
            + down * math.sin(self.pitch)
        )

        vertical = (
            math.sin(self.pitch)
            - down * math.cos(self.pitch)
        )

        if vertical >= -0.001:
            return None

        scale = -self.camera_z / vertical

        x = self.camera_x + scale * forward
        y = -scale * right

        if not np.isfinite([x, y]).all():
            return None

        if not 1.0 <= x <= 40.0:
            return None

        if abs(y) > 8.0:
            return None

        return [float(x), float(y)]

    def project_path(self, pixel_path):

        ground_path = []

        for u, v in pixel_path:

            point = self.pixel_to_ground(u, v)

            if point is not None:
                ground_path.append(point)

        ground_path.sort(key=lambda p: p[0])

        return ground_path

