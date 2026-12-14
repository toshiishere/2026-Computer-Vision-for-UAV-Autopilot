"""Align with the configured ArUco marker using midterm/mission_test.py control.

Run from the repository root: .venv/Scripts/python.exe lab10/lab10.py
Uses the local camera.xml (copied from midterm) and DICT_4X4_250, assuming a 15 cm marker.
Distance is measured from the camera optical center, not the drone body.
Match marker-3 alignment in midterm/mission_test.py: face the marker normal,
center height, and hold perpendicular marker-plane distance at 100 cm.

1: takeoff and align | T: resume | Space/3: hover | 2: land | Q/Esc: quit
F: start line following immediately (already airborne; skips alignment)
W/S: forward/back | A/D: left/right | Z/X: up/down | C/V: yaw
Manual movement pauses alignment until T. Focus the video window for keys.
After ALIGN_HOLD_FRAMES consecutive aligned frames, switch to follow_line(frame).
Each start of line following first strafes right for one second.
Space pauses either stage; T restarts marker alignment.
RC movement is non-blocking; takeoff and landing wait for completion.
Gains are initial values and need flight tuning.
"""
import argparse
import logging
import math
from math import atan2, degrees, isfinite, sqrt
from pathlib import Path
from time import monotonic

from pid import PID

import cv2
import numpy as np

# Copied from midterm/mission_test.py, including all alignment parameters.
MARKER_LENGTH = 15.0
TARGET_DISTANCE_3 = 100.0
MAX_SPEED = 30
DEADBAND = 3.0
M45_TARGET_DISTANCE = 150.0
M45_DEADBAND = 3.0
M45_MAX_SPEED = 30
ALIGN_HOLD_FRAMES = 3
M45_YAW_DEADBAND = 3.0
M45_MAX_YAW_SPEED = 30
ALIGN_YAW_KP = 0.4
TARGET_DISTANCE = TARGET_DISTANCE_3

STOP = (0, 0, 0, 0)
TARGET_ID = 2
FRAME_TIMEOUT = 0.3
MANUAL_TIMEOUT = 0.3
FOLLOW_ENTRY_SECONDS = 1.0
FOLLOW_ENTRY_SPEED = 20  # Positive left/right RC: strafe right.

MOVEMENT = {
    ord('w'): (0, 20, 0, 0), ord('s'): (0, -20, 0, 0),
    ord('a'): (-20, 0, 0, 0), ord('d'): (20, 0, 0, 0),
    ord('z'): (0, 0, 20, 0), ord('x'): (0, 0, -20, 0),
    ord('c'): (0, 0, 0, 20), ord('v'): (0, 0, 0, -20),
}

# circular 
BLACK_THRESHOLD = 225
GAUSSIAN_BLUR_SIZE = 15
RADIUS = 200
DETECTION_RANGE = 270
CLUSTER_GAP = 25 # Maximum gap within a group (degrees)
MIN_CLUSTER_POINTS = 3
MOVE_SPEED = 10

#needed global
history_angle = 270

class AlignController:
    """Align position and yaw with the marker-plane normal for IDs 3, 4, 5.

    與 MarkerController 完全分開 (各自的 PID 物件、增益、容許誤差、限幅)，
    stage13 的 set_follow()/unset_set_follow() 不會影響它。
    """

    def __init__(self):
        self.axes = [PID(kP=0.7, kI=0.002, kD=0.1),     # 左右
                     PID(kP=0.7, kI=0.002, kD=0.15),   # 前後
                     PID(kP=ALIGN_YAW_KP, kI=0.02, kD=0.1),  # independent yaw
                     PID(kP=1.0, kI=0.1, kD=0.1)]      # optional vertical
        self.reset()

    def reset(self):
        # 清除積分/微分記憶，下次重新取得第一筆誤差
        for pid in self.axes:
            pid.initialize()
        self.ready = False

    def velocity(self, position, normal, target_distance=M45_TARGET_DISTANCE,
                 target_y=None):
        """Return (RC, aligned), using the plane normal in camera coordinates.

        The normal points into the marker (positive camera Z). At the current
        height, target a point on its normal in X/Z and face the marker plane.
        target_y enables vertical centering for marker 3; otherwise vertical RC
        remains zero. Pitch/roll are not controlled.
        """
        x, y, z = map(float, position)
        nx, ny, nz = map(float, normal)
        length = sqrt(nx*nx + ny*ny + nz*nz)
        if (not all(isfinite(v) for v in (x, y, z, nx, ny, nz, length,
                                          target_distance))
                or z <= 0 or length <= 0 or target_distance <= 0
                or (target_y is not None and not isfinite(target_y))):
            self.reset()
            return STOP, False

        nx, ny, nz = nx / length, ny / length, nz / length
        if nz < 0:
            nx, ny, nz = -nx, -ny, -nz
        horizontal_squared = nx*nx + nz*nz
        if nz <= 0 or horizontal_squared < 0.01:
            self.reset()
            return STOP, False
        # n dot t is perpendicular distance. Account for fixed camera height
        # when solving for target X/Z, including markers tilted vertically.
        scale = (target_distance - ny*y) / horizontal_squared
        heading = degrees(atan2(nx, nz))
        errors = (x - scale*nx, z - scale*nz, heading)
        if target_y is not None:
            errors += (target_y - y,)

        if not self.ready:
            # 第一次取得誤差時，把 prevError 設成目前誤差，避免微分項暴衝
            for pid, error in zip(self.axes, errors):
                pid.initialize()
                pid.prevError = error
            self.ready = True

        speeds = []
        tolerances = (M45_DEADBAND, M45_DEADBAND, M45_YAW_DEADBAND)
        limits = (M45_MAX_SPEED, M45_MAX_SPEED, M45_MAX_YAW_SPEED)
        if target_y is not None:
            tolerances += (DEADBAND,)
            limits += (MAX_SPEED,)
        for pid, error, tolerance, limit in zip(self.axes, errors, tolerances, limits):
            output = pid.update(error, sleep=0)
            speeds.append(0 if abs(error) <= tolerance else
                          int(round(max(-limit, min(limit, output)))))

        in_tolerance = all(abs(e) <= tol for e, tol in zip(errors, tolerances))
        lr, fb, yaw = speeds[:3]
        vertical = speeds[3] if target_y is not None else 0
        return (lr, fb, vertical, yaw), in_tolerance


class RCLogFilter(logging.Filter):
    def filter(self, record):
        return not (record.levelno == logging.INFO and
                    record.getMessage().startswith("Send command (no response expected): 'rc "))


def load_calibration(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not storage.isOpened():
            raise ValueError(f'Cannot open calibration: {path}')
        intrinsic = storage.getNode('intrinsic').mat()
        distortion = storage.getNode('distortion').mat()
        if intrinsic is None or distortion is None:
            raise ValueError('Calibration must contain intrinsic and distortion matrices')
        return intrinsic, distortion
    finally:
        storage.release()


def detect_pose(frame, dictionary, parameters, detector, intrinsic, distortion, size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if detector is None:  # OpenCV 4.4, as used in this workspace.
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
    else:
        corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    for index, marker_id in enumerate(ids.flatten()):
        if int(marker_id) == TARGET_ID:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                [corners[index]], size, intrinsic, distortion)
            return rvecs[0].reshape(3), tvecs[0].reshape(3)
    return None


def follow_line(frame):
    """Called once per fresh BGR frame after alignment completes.

    Return (left_right, forward_backward, up_down, yaw), each -100..100.
    The main loop sends this RC command. Return STOP when no line is found.
    Keep this function non-blocking so keyboard controls keep working.
    """
    command = STOP
    # ================= YOUR LINE FOLLOWER STARTS HERE =================

    global history_angle
    
    h, w = frame.shape[:2]
    center = (w // 2, h // 2)

    previous_angle = history_angle

    # 1. Edge detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur_gray = cv2.GaussianBlur(
        gray, (GAUSSIAN_BLUR_SIZE, GAUSSIAN_BLUR_SIZE), 0
    )

    edges = cv2.Canny(
        blur_gray, 50, 150
    )

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # 2. Dynamic circular mask
    mask = np.zeros_like(edges)

    cv2.ellipse(
        mask,
        center,
        (RADIUS, RADIUS),
        previous_angle,
        -DETECTION_RANGE / 2,
        DETECTION_RANGE / 2,
        255,
        3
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
            gaps > CLUSTER_GAP
        )[0] + 1

        clusters = np.split(
            sorted_angles, split_indices
        )

        # Handle wraparound when detecting a full circle
        if DETECTION_RANGE == 360 and len(clusters) > 1:
            wrap_gap = (
                clusters[0][0] + 360 - clusters[-1][-1]
            )

            if wrap_gap <= CLUSTER_GAP:
                merged = np.concatenate(
                    (clusters[-1], clusters[0] + 360)
                )
                clusters = [merged] + clusters[1:-1]

        # 7. Calculate direction of each cluster
        for cluster in clusters:

            if len(cluster) < MIN_CLUSTER_POINTS:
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
                    (a - previous_angle + 180) % 360 - 180
                )
            )

            detected = True

    # 9. Visualization
    output = frame.copy()

    cv2.ellipse(
        output,
        center,
        (RADIUS, RADIUS),
        previous_angle,
        -DETECTION_RANGE / 2,
        DETECTION_RANGE / 2,
        (255, 0, 0),
        2
    )

    output[intersections > 0] = (0, 0, 255)

    # Draw every candidate in yellow
    for angle in candidates:

        rad = math.radians(angle)

        point = (
            int(center[0] + RADIUS * math.cos(rad)),
            int(center[1] + RADIUS * math.sin(rad))
        )

        cv2.circle(output, point, 6, (0, 255, 255), -1)

        cv2.line(
            output, center, point, (0, 255, 255), 1
        )

    # Draw selected direction in green
    if detected:

        rad = math.radians(history_angle)

        target = (
            int(center[0] + RADIUS * math.cos(rad)),
            int(center[1] + RADIUS * math.sin(rad))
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

    # cv2.imshow("Edges", edges)
    # cv2.imshow("Mask", mask)
    # cv2.imshow("Intersections", intersections)
    cv2.imshow("Follow Line", output)

    rad = math.radians(history_angle)

    left_right = int(MOVE_SPEED * math.cos(rad))
    up_down = int(-MOVE_SPEED * math.sin(rad))

    left_right = int(np.clip(left_right, -100, 100))
    up_down = int(np.clip(up_down, -100, 100))

    command =  (left_right, 0, 2*up_down, 0)


    # ================== YOUR LINE FOLLOWER ENDS HERE ==================

    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marker-size', type=float, default=MARKER_LENGTH,
                        help='Printed marker side length in cm (default: midterm 15)')
    parser.add_argument('--calibration', type=Path,
                        default=Path(__file__).resolve().with_name('camera.xml'))
    args = parser.parse_args()
    if not np.isfinite(args.marker_size) or args.marker_size <= 0:
        parser.error('--marker-size must be positive and finite')
    intrinsic, distortion = load_calibration(args.calibration)
    from djitellopy import Tello

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
    parameters = (aruco.DetectorParameters() if hasattr(aruco, 'DetectorParameters')
                  else aruco.DetectorParameters_create())
    detector = aruco.ArucoDetector(dictionary, parameters) if hasattr(aruco, 'ArucoDetector') else None
    controller = AlignController()
    drone = Tello()
    log_filter = RCLogFilter()
    drone.LOGGER.addFilter(log_filter)
    window = f'Lab10 - marker {TARGET_ID} midterm normal alignment at {TARGET_DISTANCE:g} cm'
    active = False
    following_line = False
    follow_started = None
    command = manual_command = STOP
    manual_until = 0.0
    previous_frame = None
    last_frame = monotonic()
    aligned_frames = 0
    try:
        drone.connect()
        print(__doc__)
        print(f'Battery: {drone.get_battery()}%')
        drone.streamon()
        reader = drone.get_frame_read()        
        cv2.namedWindow(window)
        while True:
            key = cv2.waitKey(20)
            key = (key & 0xff) if key >= 0 else -1
            if ord('A') <= key <= ord('Z'):
                key += 32
            now = monotonic()
            if key in (ord('q'), 27):
                break
            if key in MOVEMENT:
                active = False
                following_line = False
                follow_started = None
                manual_command = MOVEMENT[key]
                manual_until = now + MANUAL_TIMEOUT if drone.is_flying else 0
                controller.reset()
            elif key in (ord('1'), ord('t'), ord('f'), ord('2'), ord('3'), ord(' ')):
                command = manual_command = STOP
                manual_until = 0
                active = False
                following_line = False
                follow_started = None
                aligned_frames = 0
                controller.reset()
                if drone.is_flying:
                    drone.send_rc_control(*STOP)
                if key == ord('1'):
                    if not drone.is_flying:
                        drone.takeoff()
                    active = True
                elif key == ord('t'):
                    active = drone.is_flying
                elif key == ord('f'):
                    active = following_line = drone.is_flying
                elif key == ord('2') and drone.is_flying:
                    drone.land()
                now = monotonic()
            source = reader.frame
            fresh = source is not None and source.size and source is not previous_frame
            if fresh:
                previous_frame = source
                last_frame = now
                # Same DJITelloPy RGB video convention as the midterm.
                frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
                command = STOP
                aligned = False
                status = f'Marker {TARGET_ID} missing - hover'
                pose = (None if following_line else
                        detect_pose(frame, dictionary, parameters, detector,
                                    intrinsic, distortion, args.marker_size))
                if pose is not None:
                    rvec, tvec = pose
                    try:
                        x, y, z = map(float, tvec)
                        if not np.all(np.isfinite(tvec)) or z <= 0:
                            raise ValueError("Invalid marker pose")
                        # Same Rodrigues normal extraction/sign convention as mission_test.
                        rotation, _ = cv2.Rodrigues(rvec)
                        normal = rotation[:, 2]
                        if normal[2] < 0:
                            normal = -normal
                        heading = degrees(atan2(normal[0], normal[2]))
                        distance = float(np.dot(tvec, normal))
                        cv2.drawFrameAxes(frame, intrinsic, distortion, rvec, tvec, args.marker_size / 2)
                        if active and drone.is_flying:
                            command, aligned = controller.velocity(
                                tvec, normal, target_distance=TARGET_DISTANCE, target_y=0)
                        status = (f'Plane distance: {distance:.1f} cm | '
                                  f'Heading error: {heading:.1f} deg')
                        offset_text = f'Plane/UP errors: {distance - TARGET_DISTANCE:.1f}/{-y:.1f} cm'
                        cv2.putText(frame, offset_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, (0, 255, 255), 2)
                    except ValueError as error:
                        status = str(error) + ' - hover'
                        controller.reset()
                else:
                    controller.reset()
                aligned_frames = aligned_frames + 1 if aligned else 0
                mode = 'ALIGNING' if active else 'PAUSED'
                if aligned_frames >= ALIGN_HOLD_FRAMES:
                    following_line = True
                    controller.reset()
                if following_line and active and drone.is_flying:
                    if follow_started is None:
                        follow_started = now
                    remaining = FOLLOW_ENTRY_SECONDS - (now - follow_started)
                    if remaining > 0:
                        mode = 'STRAFE RIGHT'
                        status = f'Line follower starts in {remaining:.1f} s'
                        command = (FOLLOW_ENTRY_SPEED, 0, 0, 0)
                    else:
                        mode = 'LINE FOLLOWER'
                        status = 'Running follow_line(frame)'
                        command = follow_line(frame)
                for index, line in enumerate((
                        f'{mode} | ID {TARGET_ID} | target plane distance {TARGET_DISTANCE:g} cm', status,
                        '1: takeoff/align | T: align | F: follow line | Space: hover | 2: land | Q: quit')):
                    cv2.putText(frame, line, (10, 25 + 25 * index), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 2)
                cv2.imshow(window, frame)
            if not active:
                command = manual_command if now < manual_until else STOP
                aligned_frames = 0
            # Stop the entry strafe at its deadline even between video frames.
            if (following_line and follow_started is not None and not fresh
                    and last_frame < follow_started + FOLLOW_ENTRY_SECONDS <= now):
                command = STOP
            if now - last_frame > FRAME_TIMEOUT:
                command = STOP
                aligned_frames = 0
                controller.reset()
            if drone.is_flying:
                drone.send_rc_control(*command)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if drone.is_flying:
                try:
                    drone.send_rc_control(*STOP)
                finally:
                    drone.land()
        finally:
            try:
                drone.end()
            finally:
                cv2.destroyAllWindows()
                drone.LOGGER.removeFilter(log_filter)


if __name__ == '__main__':
    main()
