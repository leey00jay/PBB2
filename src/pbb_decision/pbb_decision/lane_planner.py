import numpy as np


class LanePlanner:

    def __init__(self):
        self.width = 960
        self.height = 540

        self.previous_path = None
        self.previous_width = {}

        self.alpha = 0.5

    def fit_lane(self, segments):

        if not segments:
            return None

        points = np.concatenate(segments, axis=0)
        points = points[np.isfinite(points).all(axis=1)]

        if len(points) < 15:
            return None

        x = points[:, 0]
        y = points[:, 1]

        if np.ptp(y) < 25:
            return None

        degree = 2 if len(np.unique(y)) >= 3 else 1
        coeff = np.polyfit(y, x, degree)

        return coeff, y.min(), y.max()

    def plan(self, segments):

        left = self.fit_lane(segments[0])
        right = self.fit_lane(segments[1])

        path = []
        state = "EMERGENCY"
        target_speed = 0.0

        y_values = np.arange(350, 521, 10)

        for y in y_values:

            lx = None
            rx = None

            if left is not None:
                if left[1] <= y <= left[2]:
                    lx = np.polyval(left[0], y)

            if right is not None:
                if right[1] <= y <= right[2]:
                    rx = np.polyval(right[0], y)

            if lx is not None and rx is not None:

                lane_width = rx - lx

                if 30 < lane_width < self.width:
                    self.previous_width[int(y)] = lane_width
                    center = (lx + rx) / 2
                else:
                    continue

            elif lx is not None:

                width = self.previous_width.get(int(y))

                if width is None:
                    continue

                center = lx + width / 2

            elif rx is not None:

                width = self.previous_width.get(int(y))

                if width is None:
                    continue

                center = rx - width / 2

            else:
                continue

            if 0 <= center < self.width:
                path.append([center, y])

        if len(path) < 5:

            self.previous_path = None

            return {
                "path": [],
                "state": "EMERGENCY",
                "target_speed": 0.0,
                "path_valid": False
            }

        path = np.asarray(path, dtype=float)

        if self.previous_path is not None:

            if (
                self.previous_path.shape == path.shape
                and np.array_equal(
                    self.previous_path[:, 1],
                    path[:, 1]
                )
            ):
                path[:, 0] = (
                    self.alpha * path[:, 0]
                    + (1 - self.alpha)
                    * self.previous_path[:, 0]
                )

        self.previous_path = path.copy()

        if left is not None and right is not None:

            state = "NORMAL"
            target_speed = 5.0

        else:

            state = "CAUTION"
            target_speed = 2.0

        return {
            "path": path.tolist(),
            "state": state,
            "target_speed": target_speed,
            "path_valid": True
        }
