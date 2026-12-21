"""Shared ArUco pose estimation, marker masking, and alignment control."""
from math import atan2, ceil, degrees, isfinite, sqrt
from time import monotonic

import cv2
import numpy as np

from .config import (
    ARUCO_ALIGN_DISTANCE_CM, ARUCO_ALIGN_HOLD_FRAMES, ARUCO_ALIGN_MAX_HORIZONTAL_SPEED,
    ARUCO_ALIGN_MAX_VERTICAL_SPEED, ARUCO_ALIGN_MAX_YAW_SPEED, ARUCO_ALIGN_POSITION_DEADBAND,
    ARUCO_ALIGN_VERTICAL_DEADBAND, ARUCO_ALIGN_YAW_DEADBAND, ARUCO_ALIGN_YAW_KP,
    ARUCO_DETECTION_MAX_WIDTH, ARUCO_FULL_SCAN_INTERVAL, ARUCO_MARKER_SIZE_CM,
    ARUCO_MASK_BOTTOM_PADDING, ARUCO_MASK_HOLD, ARUCO_MASK_MIN_PADDING, ARUCO_MASK_PADDING,
    LANDING_ALIGN_MAX_YAW_SPEED, LANDING_MARKER_ID, MIN_FLIGHT_TOF,
    UNDER_BOARD_ALIGNMENT_DISTANCE_CM, UNDER_BOARD_ALIGNMENT_HEIGHT_OFFSET_CM,
    UNDER_BOARD_ALIGNMENT_HEIGHT_TOLERANCE_CM, UNDER_BOARD_ALIGNMENT_POSITION_TOLERANCE_CM,
    UNDER_BOARD_ALIGNMENT_YAW_TOLERANCE_DEG, UNDER_BOARD_MARKER_ID,
    WALL_ENTRY_ALIGN_IN_TOLERANCE_GAIN, WALL_ENTRY_ALIGN_VERTICAL_DEADBAND_CM, WALL_ENTRY_MARKER_ID,
)

STOP = (0, 0, 0, 0)

class AlignmentPID:
    """Nonblocking PID with one shared monotonic timestamp per control frame."""

    def __init__(self, kP, kI, kD, derivative_filter_seconds=0.0, integral_limit=None):
        self.kP, self.kI, self.kD = kP, kI, kD
        self.derivative_filter_seconds = derivative_filter_seconds
        self.integral_limit = integral_limit
        self.initialize()

    def initialize(self, now=None, error=0.0):
        self.previous_time = monotonic() if now is None else now
        self.previous_error = error
        self.integral = 0.0
        self.derivative = 0.0

    def update(self, error, now):
        dt = max(0.0, now - self.previous_time)
        self.integral += error * dt
        if self.integral_limit is not None:
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        derivative = (error - self.previous_error) / dt if dt > 0 else 0.0
        if self.derivative_filter_seconds and dt > 0:
            weight = dt / (dt + self.derivative_filter_seconds)
            derivative = self.derivative + weight * (derivative - self.derivative)
        self.derivative = derivative
        self.previous_time, self.previous_error = now, error
        return self.kP * error + self.kI * self.integral + self.kD * derivative


class AlignController:
    """Align position and yaw to a marker plane."""

    def __init__(self, gains=None, derivative_filter_seconds=0.0):
        if gains is None:
            gains = ((1.0, 0.0, 0.1), (1.0, 0.0, 0.0),
                     (ARUCO_ALIGN_YAW_KP, 0.02, 0.1), (1.0, 0.1, 0.1))
        self.axes = [AlignmentPID(*axis_gains, derivative_filter_seconds=derivative_filter_seconds)
                     for axis_gains in gains]
        self.reset()

    def reset(self):
        now = monotonic()
        for pid in self.axes:
            pid.initialize(now)
        self.ready = False

    def velocity(self, position, normal, target_distance=ARUCO_ALIGN_DISTANCE_CM,
                 target_y=None, *, vertical_deadband=ARUCO_ALIGN_VERTICAL_DEADBAND,
                 yaw_speed_limit=ARUCO_ALIGN_MAX_YAW_SPEED, in_tolerance_gain=None, center_on_camera_x=False,
                 position_deadband=ARUCO_ALIGN_POSITION_DEADBAND, yaw_deadband=ARUCO_ALIGN_YAW_DEADBAND):
        """Return (RC, aligned), using the plane normal in camera coordinates.

        The normal points into the marker (positive camera Z). At the current
        height, target a point on its normal in X/Z and face the marker plane.
        target_y enables vertical centering; otherwise vertical RC
        remains zero. Pitch/roll are not controlled.
        """
        x, y, z = map(float, position)
        nx, ny, nz = map(float, normal)
        length = sqrt(nx*nx + ny*ny + nz*nz)
        if (not all(isfinite(v) for v in (x, y, z, nx, ny, nz, length))
                or z <= 0 or length <= 0
                or (target_distance is not None and (not isfinite(target_distance) or target_distance <= 0))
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
        heading = degrees(atan2(nx, nz))
        if yaw_speed_limit == 0:
            distance_error = 0.0 if target_distance is None else nx*x + ny*y + nz*z - target_distance
            errors = (x, distance_error, 0.0)
        elif target_distance is None:
            errors = (x, 0.0, heading)
        else:
            scale = (target_distance - ny*y) / horizontal_squared
            lateral_error = x if center_on_camera_x else x - scale*nx
            errors = (lateral_error, z - scale*nz, heading)
        if target_y is not None:
            errors += (target_y - y,)

        now = monotonic()
        if not self.ready:
            for pid, error in zip(self.axes, errors):
                pid.initialize(now)
                pid.previous_error = error
            self.ready = True

        speeds = []
        tolerances = (position_deadband, position_deadband, yaw_deadband)
        limits = (ARUCO_ALIGN_MAX_HORIZONTAL_SPEED, ARUCO_ALIGN_MAX_HORIZONTAL_SPEED, yaw_speed_limit)
        if target_y is not None:
            tolerances += (vertical_deadband,)
            limits += (ARUCO_ALIGN_MAX_VERTICAL_SPEED,)
        in_tolerance = all(abs(e) <= tol for e, tol in zip(errors, tolerances))
        gain = in_tolerance_gain if in_tolerance and in_tolerance_gain is not None else 1.0
        for pid, error, tolerance, limit in zip(self.axes, errors, tolerances, limits):
            output = pid.update(error, now) * gain
            speeds.append(0 if in_tolerance_gain is None and abs(error) <= tolerance else
                          int(round(max(-limit, min(limit, output)))))

        lr, fb, yaw = speeds[:3]
        vertical = speeds[3] if target_y is not None else 0
        return (lr, fb, vertical, yaw), in_tolerance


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

    def _pose(self, gray, corners):
        points = corners.reshape(4, 1, 2).copy()
        cv2.cornerSubPix(gray, points, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 15, 0.01))
        points = points.reshape(1, 4, 2)
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [points], self.size, self.intrinsic, self.distortion)
        return (rvecs[0].reshape(3), tvecs[0].reshape(3)), points

    def detect_instances(self, gray, marker_id):
        """Return every visible copy of the requested ID, ordered left to right."""
        corners, ids = self._detect(gray)
        if ids is None:
            return []
        detections = [self._pose(gray, points.astype(np.float32))
                      for points, found_id in zip(corners, ids.flat) if found_id == marker_id]
        return sorted(detections, key=lambda detection: float(detection[1][..., 0].mean()))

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
            pose, markers[target_id] = self._pose(gray, markers[target_id])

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


def marker_plane(pose):
    """Get the normal and perpendicular range of a valid camera-space marker pose."""
    if pose is None:
        return None
    rotation_vector, position = pose
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(rotation_vector))) or position[2] <= 0:
        return None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    normal = rotation[:, 2]
    if normal[2] < 0:
        normal = -normal
    return normal, float(np.dot(position, normal))


def align_marker(frame, marker_id, detection, vision, controller,
                 target_distance=ARUCO_ALIGN_DISTANCE_CM, target_y=0, *,
                 in_tolerance_gain=None, center_on_camera_x=False):
    """Draw the current detection and calculate alignment for its target pose."""
    is_wall_entry = marker_id == WALL_ENTRY_MARKER_ID
    yaw_speed_limit = LANDING_ALIGN_MAX_YAW_SPEED if marker_id == LANDING_MARKER_ID else ARUCO_ALIGN_MAX_YAW_SPEED
    vertical_deadband = ARUCO_ALIGN_VERTICAL_DEADBAND
    position_deadband = ARUCO_ALIGN_POSITION_DEADBAND
    yaw_deadband = ARUCO_ALIGN_YAW_DEADBAND
    if is_wall_entry:
        vertical_deadband = WALL_ENTRY_ALIGN_VERTICAL_DEADBAND_CM
        if in_tolerance_gain is None:
            in_tolerance_gain = WALL_ENTRY_ALIGN_IN_TOLERANCE_GAIN
    elif marker_id == UNDER_BOARD_MARKER_ID:
        vertical_deadband = UNDER_BOARD_ALIGNMENT_HEIGHT_TOLERANCE_CM
        position_deadband = UNDER_BOARD_ALIGNMENT_POSITION_TOLERANCE_CM
        yaw_deadband = UNDER_BOARD_ALIGNMENT_YAW_TOLERANCE_DEG
    pose, corners, ids = detection
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    plane = marker_plane(pose)
    if plane is None:
        controller.reset()
        status = f'Marker {marker_id} missing - hover' if pose is None else 'Invalid marker pose - hover'
        return STOP, False, status
    normal, distance = plane
    rotation_vector, position = pose
    cv2.drawFrameAxes(frame, vision.intrinsic, vision.distortion,
                      rotation_vector, position, vision.size / 2)
    command, aligned = controller.velocity(
        position, normal, target_distance=target_distance, target_y=target_y,
        vertical_deadband=vertical_deadband, yaw_speed_limit=yaw_speed_limit,
        in_tolerance_gain=in_tolerance_gain, center_on_camera_x=center_on_camera_x,
        position_deadband=position_deadband, yaw_deadband=yaw_deadband)
    target = '' if target_distance is None else f'/{target_distance:g}'
    status = f'Align ID {marker_id} | Plane {distance:.1f}{target} cm'
    if yaw_speed_limit:
        heading = degrees(atan2(normal[0], normal[2]))
        status += f' | Yaw {heading:.1f} deg'
    else:
        status += f' | Side error {position[0]:.1f} cm'
    if target_y is not None:
        status += f' | Height error {target_y - position[1]:.1f} cm'
    return command, aligned, status


def align_under_board_marker(frame, detection, vision, controller, tof, *, in_tolerance_gain=None):
    """Align to ID 3's pose, using ToF to protect floor clearance."""
    command, aligned, status = align_marker(
        frame, UNDER_BOARD_MARKER_ID, detection, vision, controller,
        target_distance=UNDER_BOARD_ALIGNMENT_DISTANCE_CM,
        target_y=-UNDER_BOARD_ALIGNMENT_HEIGHT_OFFSET_CM, in_tolerance_gain=in_tolerance_gain)
    if tof <= MIN_FLIGHT_TOF:
        return (0, 0, max(0, command[2]), 0), False, f'{status} | Low floor clearance'
    return command, aligned, status
