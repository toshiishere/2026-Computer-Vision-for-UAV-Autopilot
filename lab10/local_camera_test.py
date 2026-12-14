"""Laptop-camera sandbox for circle / black-line intersection development.

Run: .venv/Scripts/python.exe lab10/test_blackline.py
Use --camera 1 to try another camera. Q or Esc closes the preview.
follow_line is an independent copy from align_aruco.py; edit it here freely.
Returned RC values are displayed only. No drone connection is made.
"""
import argparse

import cv2
import numpy as np
# from math import atan2, degrees
import math

# Global parameters
history_angle = 270
detection_range = 270

radius = 100
kernel_size = 15
low_threshold = 50
high_threshold = 150
mask_thickness = 5

# New parameters
cluster_gap = 25       # Maximum gap within a group (degrees)
min_cluster_points = 3
move_speed = 100


def angle_difference(a, b):
    return (a - b + 180) % 360 - 180


def follow_line(frame):
    global history_angle

    h, w = frame.shape[:2]
    center = (w // 2, h // 2)

    previous_angle = history_angle

    # 1. Edge detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur_gray = cv2.GaussianBlur(
        gray, (kernel_size, kernel_size), 0
    )

    edges = cv2.Canny(
        blur_gray, low_threshold, high_threshold
    )

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # 2. Dynamic circular mask
    mask = np.zeros_like(edges)

    cv2.ellipse(
        mask,
        center,
        (radius, radius),
        previous_angle,
        -detection_range / 2,
        detection_range / 2,
        255,
        mask_thickness
    )

    # 3. Find intersections
    intersections = cv2.bitwise_and(edges, mask)

    ys, xs = np.where(intersections > 0)

    candidates = []
    detected = False

    if len(xs) > 0:

        # 4. Calculate angle of each intersection
        dx = xs - center[0]
        dy = ys - center[1]

        angles = np.degrees(np.arctan2(dy, dx)) % 360

        # Convert to relative angles
        relative_angles = (
            angles - previous_angle + 180
        ) % 360 - 180

        # 5. Sort angles
        sorted_angles = np.sort(relative_angles)

        # 6. Split into separate clusters
        gaps = np.diff(sorted_angles)

        split_indices = np.where(
            gaps > cluster_gap
        )[0] + 1

        clusters = np.split(
            sorted_angles, split_indices
        )

        # Handle wraparound when detecting a full circle
        if detection_range == 360 and len(clusters) > 1:
            wrap_gap = (
                clusters[0][0] + 360 - clusters[-1][-1]
            )

            if wrap_gap <= cluster_gap:
                merged = np.concatenate(
                    (clusters[-1], clusters[0] + 360)
                )
                clusters = [merged] + clusters[1:-1]

        # 7. Calculate direction of each cluster
        for cluster in clusters:

            if len(cluster) < min_cluster_points:
                continue

            candidate = (
                previous_angle + np.mean(cluster)
            ) % 360

            candidates.append(candidate)

        # 8. Select candidate closest to history
        if candidates:

            history_angle = min(
                candidates,
                key=lambda a: abs(
                    angle_difference(a, previous_angle)
                )
            )

            detected = True

    # 9. Visualization
    output = frame.copy()

    cv2.ellipse(
        output,
        center,
        (radius, radius),
        previous_angle,
        -detection_range / 2,
        detection_range / 2,
        (255, 0, 0),
        2
    )

    output[intersections > 0] = (0, 0, 255)

    # Draw every candidate in yellow
    for angle in candidates:

        rad = math.radians(angle)

        point = (
            int(center[0] + radius * math.cos(rad)),
            int(center[1] + radius * math.sin(rad))
        )

        cv2.circle(output, point, 6, (0, 255, 255), -1)

        cv2.line(
            output, center, point, (0, 255, 255), 1
        )

    # Draw selected direction in green
    if detected:

        rad = math.radians(history_angle)

        target = (
            int(center[0] + radius * math.cos(rad)),
            int(center[1] + radius * math.sin(rad))
        )

        cv2.arrowedLine(
            output, center, target, (0, 255, 0), 3
        )

    cv2.circle(output, center, 5, (0, 255, 0), -1)

    cv2.putText(
        output,
        f"Angle: {history_angle:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.putText(
        output,
        f"Candidates: {len(candidates)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.imshow("Edges", edges)
    cv2.imshow("Mask", mask)
    cv2.imshow("Intersections", intersections)
    cv2.imshow("Follow Line", output)

    rad = math.radians(history_angle)

    left_right = int(move_speed * math.cos(rad))
    up_down = int(-move_speed * math.sin(rad))

    left_right = int(np.clip(left_right, -100, 100))
    up_down = int(np.clip(up_down, -100, 100))

    return (left_right, 0, up_down, 0)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0, help='Laptop camera index (default: 0)')
    args = parser.parse_args()
    window = 'Black line / circle - laptop camera'
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError(f'Cannot open camera {args.camera}; try --camera 1')
        cv2.namedWindow(window)
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError('Camera stopped supplying frames')
            # VideoCapture already supplies BGR, matching follow_line input.
            # Draw your intersection results on frame inside follow_line.
            command = follow_line(frame)
            cv2.putText(frame, f'Preview RC: {command} | Q/Esc: quit',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
