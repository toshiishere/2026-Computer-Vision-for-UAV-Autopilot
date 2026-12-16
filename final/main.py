"""Lab11 Christmas tree mission (Tello / OpenCV).

Run: .venv/Scripts/python.exe lab11/main.py
1: takeoff, align to ArUco 2, then follow the Christmas route.
T: restart alignment with ID 2 while flying.
F: start following immediately, initially looking up, while flying.
Seeing ID 4 during following switches to alignment, then lands automatically.
Space/3: hover | 2: land | Q/Esc: quit
W/S: forward/back | A/D: left/right | Z/X: up/down | C/V: yaw
Manual movement pauses the mission. No automatic takeoff on launch.
"""
import argparse
import logging
import sys
from math import atan2, ceil, degrees, isfinite, sqrt
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

# Support both direct execution and `python -m lab11.main`.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab11.christmax import (
    ChristmasFollower, CONFIG, MIN_FLIGHT_TOF, TOF_MAX_GAP, TOF_MAX_VALID,
)

# Copied from midterm/mission_test.py, including all alignment parameters.
MARKER_LENGTH = 15.0
TARGET_DISTANCE_3 = 100.0
MAX_SPEED = 50
DEADBAND = 3.0
ARUCO_ALIGN_DEFAULT_DISTANCE = 150.0
ARUCO_ALIGN_POSITION_DEADBAND = 3.0
ARUCO_ALIGN_MAX_HORIZONTAL_SPEED = 30
ALIGN_HOLD_FRAMES = 3
ARUCO_ALIGN_YAW_DEADBAND = 3.0
ARUCO_ALIGN_MAX_YAW_SPEED = 30
ALIGN_YAW_KP = 0.4
TARGET_DISTANCE = TARGET_DISTANCE_3

STOP = (0, 0, 0, 0)
START_ID = 2
END_ID = 4
FRAME_TIMEOUT = 0.3
MANUAL_TIMEOUT = 0.3
ARUCO_DETECTION_MAX_WIDTH = 640
ARUCO_FULL_SCAN_INTERVAL = 0.2  # Full-resolution fallback for small/missed markers.
ARUCO_MASK_PADDING = 0.6  # Extra margin on EACH side, relative to marker size.
ARUCO_MASK_BOTTOM_PADDING = 1.1  # Marker sits high on A4; include lower paper/tape.
ARUCO_MASK_MIN_PADDING = 12  # Pixels at the original camera resolution.
ARUCO_MASK_HOLD = 0.3  # Retain exclusions briefly across missed detections.

MOVEMENT = {
    ord('w'): (0, 20, 0, 0), ord('s'): (0, -20, 0, 0),
    ord('a'): (-20, 0, 0, 0), ord('d'): (20, 0, 0, 0),
    ord('z'): (0, 0, 20, 0), ord('x'): (0, 0, -20, 0),
    ord('c'): (0, 0, 0, 20), ord('v'): (0, 0, 0, -20),
}

class AlignmentPID:
    """Nonblocking PID with one shared monotonic timestamp per control frame."""

    def __init__(self, kP, kI, kD):
        self.kP, self.kI, self.kD = kP, kI, kD
        self.initialize()

    def initialize(self, now=None):
        self.prevTime = monotonic() if now is None else now
        self.prevError = 0.0
        self.integral = 0.0

    def update(self, error, now):
        dt = max(0.0, now - self.prevTime)
        self.integral += error * dt
        derivative = (error - self.prevError) / dt if dt > 0 else 0.0
        self.prevTime, self.prevError = now, error
        return self.kP * error + self.kI * self.integral + self.kD * derivative


class AlignController:
    """Align position and yaw to a marker plane."""

    def __init__(self):
        self.axes = [AlignmentPID(kP=0.7, kI=0.002, kD=0.1),
                     AlignmentPID(kP=0.7, kI=0.002, kD=0.15),
                     AlignmentPID(kP=ALIGN_YAW_KP, kI=0.02, kD=0.1),
                     AlignmentPID(kP=1.0, kI=0.1, kD=0.1)]
        self.reset()

    def reset(self):
        # 清除積分/微分記憶，下次重新取得第一筆誤差
        now = monotonic()
        for pid in self.axes:
            pid.initialize(now)
        self.ready = False

    def velocity(self, position, normal, target_distance=ARUCO_ALIGN_DEFAULT_DISTANCE,
                 target_y=None):
        """Return (RC, aligned), using the plane normal in camera coordinates.

        The normal points into the marker (positive camera Z). At the current
        height, target a point on its normal in X/Z and face the marker plane.
        target_y enables vertical centering; otherwise vertical RC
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

        now = monotonic()
        if not self.ready:
            # 第一次取得誤差時，把 prevError 設成目前誤差，避免微分項暴衝
            for pid, error in zip(self.axes, errors):
                pid.initialize(now)
                pid.prevError = error
            self.ready = True

        speeds = []
        tolerances = (ARUCO_ALIGN_POSITION_DEADBAND, ARUCO_ALIGN_POSITION_DEADBAND, ARUCO_ALIGN_YAW_DEADBAND)
        limits = (ARUCO_ALIGN_MAX_HORIZONTAL_SPEED, ARUCO_ALIGN_MAX_HORIZONTAL_SPEED, ARUCO_ALIGN_MAX_YAW_SPEED)
        if target_y is not None:
            tolerances += (DEADBAND,)
            limits += (MAX_SPEED,)
        for pid, error, tolerance, limit in zip(self.axes, errors, tolerances, limits):
            output = pid.update(error, now)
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


class ArucoVision:
    """Detect once for alignment and exclusions; pose uses original pixel coordinates."""

    def __init__(self, intrinsic, distortion, size):
        self.intrinsic, self.distortion, self.size = intrinsic, distortion, size
        aruco = cv2.aruco
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
        self.parameters = (aruco.DetectorParameters() if hasattr(aruco, 'DetectorParameters')
                           else aruco.DetectorParameters_create())
        self.detector = (aruco.ArucoDetector(self.dictionary, self.parameters)
                         if hasattr(aruco, 'ArucoDetector') else None)
        self.last_full_scan = float('-inf')
        self.recent = {}
        self.exclusion_rectangles = []

    def _detect(self, gray):
        if self.detector is None:
            return cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)[:2]
        return self.detector.detectMarkers(gray)[:2]

    def detect(self, gray, target_id, now):
        h, w = gray.shape
        scale = min(1.0, ARUCO_DETECTION_MAX_WIDTH / w)
        small = (cv2.resize(gray, (round(w * scale), round(h * scale)),
                            interpolation=cv2.INTER_AREA) if scale < 1 else gray)
        corners, ids = self._detect(small)
        markers = {}
        if ids is not None:
            # X/Y can have slightly different scale factors after rounding.
            factors = np.array([w / small.shape[1], h / small.shape[0]], np.float32)
            markers = {int(marker_id): points.astype(np.float32) * factors
                       for marker_id, points in zip(ids.flatten(), corners)}
        if (scale < 1 and target_id not in markers
                and now - self.last_full_scan >= ARUCO_FULL_SCAN_INTERVAL):
            corners, ids = self._detect(gray)
            self.last_full_scan = now
            if ids is not None:
                markers.update({int(marker_id): points.astype(np.float32)
                                for marker_id, points in zip(ids.flatten(), corners)})

        pose = None
        if target_id in markers:
            points = markers[target_id].reshape(4, 1, 2).copy()
            cv2.cornerSubPix(gray, points, (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 15, 0.01))
            markers[target_id] = points.reshape(1, 4, 2)
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                [markers[target_id]], self.size, self.intrinsic, self.distortion)
            pose = rvecs[0].reshape(3), tvecs[0].reshape(3)

        # Cached detections are used only for masking, never for flight alignment.
        self.recent = {marker_id: entry for marker_id, entry in self.recent.items()
                       if now - entry[1] <= ARUCO_MASK_HOLD}
        self.recent.update({marker_id: (points.copy(), now)
                            for marker_id, points in markers.items()})
        ids = np.array(list(markers), dtype=np.int32).reshape(-1, 1) if markers else None
        return pose, list(markers.values()), ids

    def line_mask(self, shape, now):
        """255 allows line detection; 0 excludes markers, paper and nearby tape."""
        h, w = shape[:2]
        allowed = np.full((h, w), 255, np.uint8)
        self.exclusion_rectangles = []
        for points, seen in self.recent.values():
            if now - seen > ARUCO_MASK_HOLD:
                continue
            points = points.reshape(4, 2)
            low, high = points.min(axis=0), points.max(axis=0)
            padding = max(ARUCO_MASK_MIN_PADDING,
                          int(ceil(float(max(high - low)) * ARUCO_MASK_PADDING)))
            left, top = np.floor(low - padding).astype(int)
            right, bottom = np.ceil(high + padding).astype(int)
            bottom = int(ceil(high[1] + max(ARUCO_MASK_MIN_PADDING,
                                          float(high[1] - low[1]) * ARUCO_MASK_BOTTOM_PADDING)))
            left, right = max(0, left), min(w - 1, right)
            top, bottom = max(0, top), min(h - 1, bottom)
            cv2.rectangle(allowed, (left, top), (right, bottom), 0, -1)
            self.exclusion_rectangles.append(((left, top), (right, bottom)))
        return allowed

    def draw_exclusions(self, frame):
        for start, end in self.exclusion_rectangles:
            cv2.rectangle(frame, start, end, (255, 0, 255), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marker-size', type=float, default=MARKER_LENGTH,
                        help='Printed marker side length in cm (default: midterm 15)')
    parser.add_argument('--calibration', type=Path,
                        default=(Path(__file__).resolve().with_name('camera.xml')
                                 if Path(__file__).resolve().with_name('camera.xml').exists()
                                 else Path(__file__).resolve().parents[1] / 'lab10' / 'camera.xml'))
    args = parser.parse_args()
    if not np.isfinite(args.marker_size) or args.marker_size <= 0:
        parser.error('--marker-size must be positive and finite')
    intrinsic, distortion = load_calibration(args.calibration)
    from djitellopy import Tello

    aruco_vision = ArucoVision(intrinsic, distortion, args.marker_size)
    follower = ChristmasFollower(CONFIG)
    controller = AlignController()
    drone = Tello()
    log_filter = RCLogFilter()
    drone.LOGGER.addFilter(log_filter)
    window = f'Lab11 - Christmas tree ({CONFIG})'
    active = False
    phase = 'align_start'
    command = manual_command = STOP
    manual_until = 0.0
    frame = None
    previous_frame = None
    last_frame = monotonic()
    aligned_frames = 0
    last_state_packet = None
    last_state_time = None
    vision_ms = aruco_ms = line_ms = frame_gap_ms = 0.0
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
                phase = 'align_start'
                follower.reset()
                manual_command = MOVEMENT[key]
                manual_until = now + MANUAL_TIMEOUT if drone.is_flying else 0
                controller.reset()
            elif key in (ord('1'), ord('t'), ord('f'), ord('2'), ord('3'), ord(' ')):
                command = manual_command = STOP
                manual_until = 0
                active = False
                phase = 'align_start'
                follower.reset()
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
                    active = drone.is_flying
                    if active:
                        phase = 'following'
                elif key == ord('2') and drone.is_flying:
                    drone.land()
                now = monotonic()
            source = reader.frame
            fresh = source is not None and source.size and source is not previous_frame
            if fresh:
                processing_started = monotonic()
                frame_gap_ms = (now - last_frame) * 1000
                line_ms = 0.0
                if now - last_frame > FRAME_TIMEOUT:
                    aligned_frames = 0
                    controller.reset()
                previous_frame = source
                last_frame = now
                # Same DJITelloPy RGB video convention as the midterm.
                frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
                # Share this untouched grayscale image with both vision paths.
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                command = STOP
                aligned = False
                target_id = END_ID if phase in ('following', 'align_end', 'complete') else START_ID
                status = f'Marker {target_id} missing - hover'
                aruco_started = monotonic()
                pose, marker_corners, marker_ids = aruco_vision.detect(gray, target_id, now)
                aruco_ms = (monotonic() - aruco_started) * 1000
                if pose is not None and phase == 'following' and active and drone.is_flying:
                    phase = 'align_end'
                    controller.reset()
                    aligned_frames = 0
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
                mode = f'ALIGN ID {target_id}' if active else 'PAUSED'
                if phase == 'complete':
                    mode = 'LANDED'
                    status = f'Aligned with ID {END_ID} - mission complete'
                if aligned_frames >= ALIGN_HOLD_FRAMES:
                    command = STOP
                    aligned_frames = 0
                    controller.reset()
                    if phase == 'align_start':
                        follower.reset()
                        phase = 'following'
                    elif phase == 'align_end':
                        drone.send_rc_control(*STOP)
                        drone.land()
                        active = False
                        phase = 'complete'
                        mode = 'LANDED'
                        status = f'Aligned with ID {END_ID} - mission complete'
                if phase == 'following' and active and drone.is_flying:
                    mode = f'FOLLOW {CONFIG.upper()} | STAGE {follower.stage}'
                    status = follower.status
                    line_started = monotonic()
                    line_mask = aruco_vision.line_mask(frame.shape, now)
                    command = follower.follow_line(frame, valid_mask=line_mask, gray=gray)
                    aruco_vision.draw_exclusions(frame)
                    line_ms = (monotonic() - line_started) * 1000
                elif marker_ids is not None:
                    cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)
                for index, line in enumerate((
                        f'{mode} | target plane distance {TARGET_DISTANCE:g} cm', status,
                        '1: takeoff/align | T: align | F: follow UP | Space: hover | 2: land | Q: quit')):
                    cv2.putText(frame, line, (10, 25 + 25 * index), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 2)
                vision_ms = (monotonic() - processing_started) * 1000
            # Refresh the clock after vision: processing time counts toward
            # frame/telemetry freshness and manual-command expiry.
            now = monotonic()
            if not active:
                command = manual_command if now < manual_until else STOP
                aligned_frames = 0
            if now - last_frame > FRAME_TIMEOUT:
                command = STOP
                aligned_frames = 0
                controller.reset()
            if drone.is_flying:
                if active and phase == 'following':
                    packet = drone.get_current_state()
                    if packet is not last_state_packet:
                        last_state_packet = packet
                        last_state_time = now
                    # Inhibit descent if ToF is missing or dangerously low.
                    # This guard applies only to autonomous line following.
                    try:
                        tof = float(packet['tof'])
                    except (KeyError, TypeError, ValueError):
                        tof = float('nan')
                    if command[2] < 0 and (not isfinite(tof) or
                            not MIN_FLIGHT_TOF < tof <= TOF_MAX_VALID or
                            last_state_time is None or now - last_state_time > TOF_MAX_GAP):
                        command = STOP
                    if follower.update_tof(packet, now, command):
                        # Do not reuse a Stage 1 command after switching stages.
                        # The next fresh frame is processed with the Stage 2 mask.
                        command = STOP
                drone.send_rc_control(*command)
            if frame is not None:
                display = frame.copy()
                sent_command = command if drone.is_flying else STOP
                rc_text = 'RC (LR, FB, UD, YAW): ' + str(sent_command)
                cv2.putText(display, rc_text, (10, display.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                timing_text = (f'Vision {vision_ms:.1f} ms | ArUco {aruco_ms:.1f} ms | '
                               f'Line {line_ms:.1f} ms | Frame gap {frame_gap_ms:.1f} ms')
                cv2.putText(display, timing_text, (10, display.shape[0] - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imshow(window, display)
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
