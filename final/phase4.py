"""Phase 4: pass under the board, align with the doll, and choose a landing marker."""
from math import atan2, cos, sin, tan

import cv2
import numpy as np

from .aruco_alignment import AlignController, STOP, align_marker
from .config import (
    ARUCO_ALIGN_DISTANCE_CM, ARUCO_ALIGN_HOLD_FRAMES, DEFAULT_ROUTE, FRAME_TIMEOUT,
    LANDING_ALIGNMENT_DISTANCE_CM, LANDING_APPROACH_HEIGHT_CM, LANDING_MARKER_ID,
    LANDING_PASS_DISTANCE_CM, LOW_FLIGHT_HEIGHT_CM,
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
            self.reset_tracking()

    def reset(self, stage='align_under_board'):
        self.step = stage
        self.altitude = FloorTelemetry()
        self.landing_barometer_cm = None
        if self.doll_vote is not None:
            self.route = None
            self.doll_vote.force_route(None)
        self.reset_tracking()

    def reset_tracking(self):
        self.aligned_frames = 0
        self.pass_ready = False
        self.marker_center = None
        self.marker_gap = None
        self.alignment.reset()

    def resume(self, now, paused_since):
        self.reset_tracking()

    def finish_pass(self, succeeded):
        self.step = 'align_doll' if succeeded else 'pass_failed'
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
        if self.step == 'align_doll':
            detection_updated = False
            if self.doll_vote is not None:
                detection_updated = self.doll_vote.update(
                    frame, None, now, full_frame=True, with_position=True)
            return self.align_doll(now, detection_updated)
        if self.step == 'climb':
            climb = altitude_velocity(LANDING_APPROACH_HEIGHT_CM, tof)
            if climb:
                return (0, 0, climb, 0), False, f'Landing approach | ToF {tof:.0f}/{LANDING_APPROACH_HEIGHT_CM:g} cm'
            self.landing_barometer_cm = self.altitude.barometer_cm
            self.step = 'align_landing'
        if self.landing_barometer_cm is None:
            self.landing_barometer_cm = self.altitude.barometer_cm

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

    def align_doll(self, now, detection_updated):
        if self.doll_vote is None or self.doll_vote.detector is None:
            self.reset_tracking()
            return STOP, False, 'YOLO unavailable | Cannot align landing doll'
        center_x = self.doll_vote.target_center_x
        target_time = self.doll_vote.target_time
        if (center_x is None or target_time is None
                or now - target_time > FRAME_TIMEOUT):
            self.reset_tracking()
            return STOP, False, 'Searching for landing doll | Hover'

        intrinsic = self.aruco_vision.intrinsic
        focal_x = float(intrinsic[0, 0])
        principal_x = float(intrinsic[0, 2])
        if not np.isfinite((center_x, focal_x, principal_x)).all() or focal_x <= 0:
            self.reset_tracking()
            return STOP, False, 'Invalid doll position or camera calibration | Hover'

        angle = atan2(center_x - principal_x, focal_x)
        position = (ARUCO_ALIGN_DISTANCE_CM * tan(angle), 0.0, ARUCO_ALIGN_DISTANCE_CM)
        normal = (sin(angle), 0.0, cos(angle))
        command, aligned = self.alignment.velocity(position, normal, target_distance=None)
        if detection_updated:
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES:
            self.step = 'climb'
            self.reset_tracking()
            return STOP, False, f'Doll aligned | Climbing to {LANDING_APPROACH_HEIGHT_CM:g} cm'
        return (command[0], 0, 0, command[3]), False, (
            f'Align landing doll | Stable {self.aligned_frames}/{ARUCO_ALIGN_HOLD_FRAMES} | FB held')

    def landing_marker(self, detections):
        if len(detections) == 2:
            left, right = detections
            self.marker_gap = float(right[1][..., 0].mean() - left[1][..., 0].mean())
            target = left if self.route == 'snorlax' else right
        elif len(detections) == 1 and self.marker_center is not None:
            target = detections[0]
            center = target[1].reshape(4, 2).mean(axis=0)
            # A different copy cannot take over when the tracked one leaves view.
            if np.linalg.norm(center - self.marker_center) >= self.marker_gap / 2:
                return None
        else:
            return None
        self.marker_center = target[1].reshape(4, 2).mean(axis=0)
        return target

    def align_landing(self, frame):
        height = LANDING_APPROACH_HEIGHT_CM + self.altitude.barometer_cm - self.landing_barometer_cm
        vertical = altitude_velocity(LANDING_APPROACH_HEIGHT_CM, height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self.aruco_vision.detect_instances(gray, LANDING_MARKER_ID)
        if self.route is None:
            route = self.doll_vote.route
            if route is None:
                status = 'Waiting for landing doll vote' if self.doll_vote.detector is not None else 'YOLO unavailable | O/P selects landing'
                return (0, 0, vertical, 0), False, status
            if len(detections) != 2:
                return (0, 0, vertical, 0), False, f'Waiting for both ID {LANDING_MARKER_ID} markers'
            self.select_route(route)
        side = 'Left' if self.route == 'snorlax' else 'Right'
        target = self.landing_marker(detections)
        if target is None:
            self.reset_tracking()
            return (0, 0, vertical, 0), False, f'Waiting for both ID {LANDING_MARKER_ID} markers | {side} landing'
        pose, corners = target
        detection = (pose, [corners], np.array([[LANDING_MARKER_ID]], dtype=np.int32))
        command, aligned, status = align_marker(
            frame, LANDING_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=LANDING_ALIGNMENT_DISTANCE_CM, target_y=None)
        self.aligned_frames = self.aligned_frames + 1 if aligned and not vertical else 0
        return (command[0], command[1], vertical, command[3]), (
            self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES), f'{side} landing | {status}'
