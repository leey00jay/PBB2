from pathlib import Path
from collections import Counter

import cv2

from test_lane_integration import process_frame, planner

folder = Path.home() / "PBB2/test_data/front_camera/images"

images = sorted(
    p for p in folder.rglob("*")
    if p.suffix.lower() in (".png", ".jpg", ".jpeg")
)

if not images:
    raise SystemExit("No images found")

print("Total images:", len(images))

counts = Counter()

for i, path in enumerate(images):

    frame = cv2.imread(str(path))

    if frame is None:
        continue

    output = process_frame(frame)

    cv2.putText(
        output,
        f"FRAME: {i+1}/{len(images)}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    valid = planner.previous_path is not None
    counts["VALID" if valid else "INVALID"] += 1

    cv2.imshow("PBB2 Decision Sequence", output)

    key = cv2.waitKey(80) & 0xFF

    if key == ord("q"):
        break

    if key == ord(" "):
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break

cv2.destroyAllWindows()

total = sum(counts.values())

print("=== TEST RESULT ===")
print("Processed frames:", total)
print("Valid path:", counts["VALID"])
print("Invalid path:", counts["INVALID"])

if total > 0:
    print(f"Path valid rate: {counts['VALID']/total*100:.2f}%")
