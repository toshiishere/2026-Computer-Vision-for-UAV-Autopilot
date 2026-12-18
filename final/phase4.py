"""Phase 4: align at the board, descend, pass under it, and choose a landing marker."""
from math import isfinite

import cv2
import numpy as np

from .aruco_alignment import AlignController, STOP, align_marker
from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, DEFAULT_ROUTE, LANDING_ALIGNMENT_DISTANCE_CM, LANDING_APPROACH_HEIGHT_CM,
    LANDING_MARKER_ID, LANDING_PASS_DISTANCE_CM, LANDING_SCAN_YAW_LIMIT_DEG, LANDING_SCAN_YAW_SPEED,
    LANDING_TARGET_LOST_FRAMES, LOW_FLIGHT_HEIGHT_CM,
    UNDER_BOARD_ALIGNMENT_DISTANCE_CM, UNDER_BOARD_MARKER_ID,
)
from .floor_telemetry import FloorTelemetry, altitude_velocity


class Phase4:
    def __init__(self, aruco_vision, route=DEFAULT_ROUTE, doll_vote=None):
        self.aruco_vision = aruco_vision
        self.alignment = AlignController()
        self.route = route
        self.doll_vote = doll_vote
        self.reset()

    def select_route(self, route):
        if self.route != route:
            self.route = route
            self.clear_landing_target()
            self.reset_tracking()

    def reset(self, stage='align_under_board'):
        self.step = stage
        self.altitude = FloorTelemetry()
        self.landing_barometer_cm = None
        if self.doll_vote is not None:
            self.route = None
            self.doll_vote.force_route(None)
        self.clear_landing_target()
        self.reset_tracking()

    def reset_tracking(self):
        self.pass_ready = False
        self.scan_center_yaw = None
        self.scan_direction = 1
        self.aligned_frames = 0
        self.marker_missing_frames = 0
        self.alignment.reset()

    def clear_landing_target(self):
        self.marker_center = None
        self.marker_gap = None

    def resume(self, now, paused_since):
        self.reset_tracking()

    def finish_pass(self, succeeded):
        self.step = 'climb' if succeeded else 'pass_failed'
        self.reset_tracking()

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)
        if not self.telemetry_fresh(now):
            self.reset_tracking()
            return STOP, False, 'Waiting for Phase 4 telemetry - hover'
        if self.doll_vote is not None and self.route is None and self.step != 'pass_failed':
            self.doll_vote.update(frame, None, now, full_frame=True)

        tof = self.altitude.tof
        if self.step == 'align_under_board':
            return self.align_under_board(frame, now)
        if self.step in ('descend_under_board', 'pass_under_board'):
            vertical = altitude_velocity(LOW_FLIGHT_HEIGHT_CM, tof)
            if vertical:
                self.pass_ready = False
                return (0, 0, vertical, 0), False, f'Descending | ToF {tof:.0f}/{LOW_FLIGHT_HEIGHT_CM:g} cm'
            self.step = 'pass_under_board'
            self.pass_ready = True
            return STOP, False, f'Under-board pass ready | {LANDING_PASS_DISTANCE_CM} cm'
        if self.step == 'pass_failed':
            return STOP, False, 'Under-board move not confirmed | Hover'
        if self.landing_barometer_cm is None:
            climb = altitude_velocity(LANDING_APPROACH_HEIGHT_CM, tof)
            if climb:
                return (0, 0, climb, 0), False, f'Landing approach | ToF {tof:.0f}/{LANDING_APPROACH_HEIGHT_CM:g} cm'
            self.landing_barometer_cm = self.altitude.barometer_cm
            self.step = 'align_landing'

        return self.align_landing(frame)

    def align_under_board(self, frame, now):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, UNDER_BOARD_MARKER_ID, now)
        command, aligned, status = align_marker(
            frame, UNDER_BOARD_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=UNDER_BOARD_ALIGNMENT_DISTANCE_CM, target_y=None)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES:
            self.step = 'descend_under_board'
            self.reset_tracking()
            return STOP, False, f'ID {UNDER_BOARD_MARKER_ID} aligned | Ready to descend'
        return command, False, status

    def landing_marker(self, detections):
        centers = [corners.reshape(4, 2).mean(axis=0) for _, corners in detections]
        if self.marker_center is None:
            if len(detections) != 2:
                return None
            index = 0 if self.route == 'snorlax' else 1
        else:
            distances = [np.linalg.norm(center - self.marker_center) for center in centers]
            if not distances:
                return None
            index = int(np.argmin(distances))
            # Match by position once locked because both markers use the same ID.
            if distances[index] >= self.marker_gap / 2:
                return None
        if len(centers) == 2:
            self.marker_gap = np.linalg.norm(centers[1] - centers[0])
        self.marker_center = centers[index]
        return detections[index]

    def landing_scan(self, vertical, status):
        try:
            yaw = float(self.altitude.packet['yaw'])
        except (KeyError, TypeError, ValueError):
            yaw = float('nan')
        if not isfinite(yaw):
            return (0, 0, vertical, 0), False, f'{status} | Waiting for yaw telemetry'
        if self.scan_center_yaw is None:
            self.scan_center_yaw = yaw
            self.scan_direction = 1
        offset = (yaw - self.scan_center_yaw + 180) % 360 - 180
        if offset >= LANDING_SCAN_YAW_LIMIT_DEG:
            self.scan_direction = -1
        elif offset <= -LANDING_SCAN_YAW_LIMIT_DEG:
            self.scan_direction = 1
        side = 'right' if self.scan_direction > 0 else 'left'
        return (0, 0, vertical, self.scan_direction * LANDING_SCAN_YAW_SPEED), False, f'{status} | Scanning {side}'

    def align_landing(self, frame):
        height = LANDING_APPROACH_HEIGHT_CM + self.altitude.barometer_cm - self.landing_barometer_cm
        vertical = altitude_velocity(LANDING_APPROACH_HEIGHT_CM, height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self.aruco_vision.detect_instances(gray, LANDING_MARKER_ID)
        waiting = f'Waiting for both ID {LANDING_MARKER_ID} markers'
        if len(detections) == 2:
            self.scan_center_yaw = None
        if self.route is None:
            if len(detections) != 2:
                return self.landing_scan(vertical, waiting)
            route = self.doll_vote.route
            if route is None:
                status = 'Waiting for landing doll vote' if self.doll_vote.detector is not None else 'YOLO unavailable | O/P selects landing'
                return (0, 0, vertical, 0), False, status
            self.select_route(route)
        side = 'Left' if self.route == 'snorlax' else 'Right'
        target = self.landing_marker(detections)
        if target is None:
            if self.marker_center is None:
                return self.landing_scan(vertical, waiting)
            self.aligned_frames = 0
            self.alignment.reset()
            self.marker_missing_frames += 1
            if self.marker_missing_frames >= LANDING_TARGET_LOST_FRAMES:
                return STOP, True, f'{side} landing target lost | Landing'
            return STOP, False, (
                f'{side} landing target missing | {self.marker_missing_frames}/{LANDING_TARGET_LOST_FRAMES}')
        self.marker_missing_frames = 0
        pose, corners = target
        detection = (pose, [corners], np.array([[LANDING_MARKER_ID]], dtype=np.int32))
        command, aligned, status = align_marker(
            frame, LANDING_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=LANDING_ALIGNMENT_DISTANCE_CM, target_y=None)
        self.aligned_frames = self.aligned_frames + 1 if aligned and not vertical else 0
        return (command[0], command[1], vertical, command[3]), (
            self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES), f'{side} landing | {status}'
