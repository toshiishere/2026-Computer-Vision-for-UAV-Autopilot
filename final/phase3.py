"""Phase 3: back away from the exit marker, turn right, and align with the under-board marker."""
import cv2

from .aruco_alignment import AlignController, STOP, align_marker, align_under_board_marker, marker_plane
from .config import (
    MIN_FLIGHT_TOF, PHASE3_ID3_IN_TOLERANCE_GAIN, UNDER_BOARD_ALIGNMENT_HOLD_FRAMES, UNDER_BOARD_MARKER_ID,
    UNDER_BOARD_SEARCH_BACK_SPEED, UNDER_BOARD_SEARCH_TIMEOUT_SECONDS,
    WALL_EXIT_BACKOFF_DISTANCE_CM, WALL_EXIT_BACKOFF_HEIGHT_CM,
    WALL_EXIT_BACKOFF_SPEED, WALL_EXIT_BACKOFF_TIMEOUT_SECONDS, WALL_EXIT_MARKER_ID,
    WALL_EXIT_PRE_TURN_DESCENT_SPEED, WALL_EXIT_PRE_TURN_DESCENT_TOF_CM,
    WALL_EXIT_TURN_DEGREES,
)
from .floor_telemetry import FloorTelemetry, altitude_velocity


class Phase3:
    def __init__(self, aruco_vision, face_distance):
        self.aruco_vision = aruco_vision
        self.face_distance = face_distance
        self.alignment = AlignController()
        self.reset()

    def reset(self, stage='reach_backoff_height'):
        self.step = stage
        self.started = None
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.altitude.reset_reference_samples()
        self.alignment.reset()
        self.turn_ready = False
        self.aligned_frames = 0

    def finish_turn(self, succeeded):
        self.step = 'align_under_board' if succeeded else 'turn_failed'
        self.started = None
        self.reset_tracking()
        self.altitude.sample_time = None

    def resume(self, now, paused_since):
        self.reset_tracking()
        if self.started is not None and paused_since is not None:
            self.started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        self.turn_ready = False
        if self.step == 'turn_failed':
            return STOP, False, 'Right turn not confirmed | Hover'
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)
        if not self.telemetry_fresh(now):
            return STOP, False, 'Waiting for Phase 3 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        if self.step == 'align_under_board':
            return self.align_under_board(frame, now, tof)
        height = self.altitude.height if self.altitude.height - tof > MIN_FLIGHT_TOF else tof
        status = f'Height {height:.0f}/{WALL_EXIT_BACKOFF_HEIGHT_CM:g} cm | ToF {tof:.0f} cm'
        vertical = (altitude_velocity(WALL_EXIT_BACKOFF_HEIGHT_CM, height)
                    if self.step == 'reach_backoff_height' else 0)
        if tof <= MIN_FLIGHT_TOF:
            self.aligned_frames = 0
            return (0, 0, max(0, vertical), 0), False, f'Clearance below reverse path too low | {status}'
        if self.step == 'turn_right':
            self.turn_ready = True
            return STOP, False, f'Right turn ready | {WALL_EXIT_TURN_DEGREES} deg'
        if self.step == 'descend_before_turn':
            if tof <= WALL_EXIT_PRE_TURN_DESCENT_TOF_CM:
                self.step = 'turn_right'
                return STOP, False, f'ToF {tof:.0f} cm reached | Ready to turn'
            if self.face_distance.detect(frame) is not None:
                self.step = 'turn_right'
                return STOP, False, 'Face detected | Ready to turn'
            return (0, 0, -WALL_EXIT_PRE_TURN_DESCENT_SPEED, 0), False, (
                f'Descending before turn | ToF {tof:.0f}/{WALL_EXIT_PRE_TURN_DESCENT_TOF_CM:g} cm')
        if self.step == 'reach_backoff_height' and vertical:
            return (0, 0, vertical, 0), False, f'Reaching backoff height | {status}'

        self.step = 'back_off'
        if self.started is None:
            self.started = now
        if now - self.started >= WALL_EXIT_BACKOFF_TIMEOUT_SECONDS:
            return STOP, False, 'Phase 3 backoff timed out - hover'

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, WALL_EXIT_MARKER_ID, now)
        plane = marker_plane(detection[0])
        command, _, marker_status = align_marker(
            frame, WALL_EXIT_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=None, target_y=None)
        if plane is None:
            return STOP, False, f'{marker_status} | {status}'
        _, distance = plane
        if distance >= WALL_EXIT_BACKOFF_DISTANCE_CM:
            self.step = 'descend_before_turn'
            return STOP, False, f'Exit marker range {distance:.0f} cm | Braking before descent'
        reverse = -min(WALL_EXIT_BACKOFF_SPEED, max(8, round((WALL_EXIT_BACKOFF_DISTANCE_CM - distance) * 0.5)))
        return (command[0], reverse, 0, command[3]), False, (
            f'Backoff ID {WALL_EXIT_MARKER_ID} | {distance:.0f}/{WALL_EXIT_BACKOFF_DISTANCE_CM:g} cm | {status}')

    def align_under_board(self, frame, now, tof):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, UNDER_BOARD_MARKER_ID, now)
        pose, _, ids = detection
        if pose is None and (ids is None or UNDER_BOARD_MARKER_ID not in ids):
            self.aligned_frames = 0
            self.alignment.reset()
            if tof <= MIN_FLIGHT_TOF:
                return STOP, False, 'Clearance below reverse path too low'
            if self.started is None:
                self.started = now
            if now - self.started >= UNDER_BOARD_SEARCH_TIMEOUT_SECONDS:
                return STOP, False, f'ID {UNDER_BOARD_MARKER_ID} search timed out | Hover'
            return (0, -UNDER_BOARD_SEARCH_BACK_SPEED, 0, 0), False, f'Backing up to find ID {UNDER_BOARD_MARKER_ID}'

        self.started = None
        command, aligned, status = align_under_board_marker(
            frame, detection, self.aruco_vision, self.alignment, tof, in_tolerance_gain=PHASE3_ID3_IN_TOLERANCE_GAIN)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= UNDER_BOARD_ALIGNMENT_HOLD_FRAMES:
            return STOP, True, f'ID {UNDER_BOARD_MARKER_ID} aligned | Ready for Phase 4'
        return command, False, status
