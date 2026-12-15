import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(
    0,
    str(Path.home() / "PBB2/PBB2_OpenCV_lane_prototype")
)

from lane_viewer import PaintDetector
from lane_planner import LanePlanner


detector = PaintDetector()
planner = LanePlanner()


def process_frame(frame):

    frame = cv2.resize(frame, (960, 540))

    output, segments, mask = detector.render(frame)

    result = planner.plan(segments)

    path = result["path"]
    state = result["state"]
    speed = result["target_speed"]

    if len(path) >= 2:

        points = np.array(path, dtype=np.int32)

        cv2.polylines(
            output,
            [points],
            False,
            (0, 165, 255),
            4
        )

        for point in points:

            cv2.circle(
                output,
                tuple(point),
                4,
                (0, 165, 255),
                -1
            )

    colors = {
        "NORMAL": (0, 255, 0),
        "CAUTION": (0, 255, 255),
        "DANGER": (0, 128, 255),
        "EMERGENCY": (0, 0, 255)
    }

    color = colors.get(state, (255, 255, 255))

    cv2.putText(
        output,
        f"STATE: {state}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        output,
        f"TARGET: {speed * 3.6:.1f} km/h",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    return output


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python3 test_lane_integration.py IMAGE")
        sys.exit(1)

    image = cv2.imread(sys.argv[1])

    if image is None:
        print("ERROR: Cannot read image")
        sys.exit(1)

    output = process_frame(image)

    cv2.imshow("PBB2 Decision Test", output)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
