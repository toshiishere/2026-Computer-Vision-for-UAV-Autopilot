"""Phase 1: center the face, cross the board, and align at the wall entry."""
import cv2

from .aruco_alignment import AlignController, STOP, align_marker
from .cas import FaceDistance, face_correction
from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, BOARD_CLIMB_TIMEOUT_SECONDS, BOARD_CROSS_SECONDS, BOARD_CROSS_SPEED,
    BOARD_FLIGHT_HEIGHT_CM, BOARD_HEIGHT_KP, BOARD_HEIGHT_TOLERANCE_CM, BOARD_VERTICAL_SPEED_LIMIT,
    FACE_CENTER_TOLERANCE_CM, FACE_DISTANCE_TOLERANCE_CM,
    MIN_FLIGHT_TOF, WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS, WALL_ENTRY_ALIGN_GAINS,
    WALL_ENTRY_FACE_DISTANCE_CM, WALL_ENTRY_MARKER_ID,
)
from .floor_telemetry import FloorTelemetry


class Phase1:
    def __init__(self, face_distance: FaceDistance, aruco_vision, doll_vote=None):
        self.face_distance = face_distance
        self.aruco_vision = aruco_vision
        self.doll_vote = doll_vote
        self.alignment = AlignController(WALL_ENTRY_ALIGN_GAINS, WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS)
        self.reset()

    def reset(self, stage='align_face'):
        self.step = stage
        self.started = None
        self.cross_elapsed = 0.0
        self.cross_barometer_cm = None
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.aligned_frames = 0
        self.cross_last_update = None
        self.altitude.reset_reference_samples()
        self.alignment.reset()
        if self.doll_vote is not None:
            self.doll_vote.reset()

    def resume(self, now, paused_since):
        self.reset_tracking()
        if self.started is not None and paused_since is not None:
            self.started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)

        if not self.telemetry_fresh(now):
            self.reset_tracking()
            return STOP, False, 'Waiting for Phase 1 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        if self.step == 'align_face':
            face = self.face_distance.detect(frame)
            if face is None:
                return STOP, False, 'Looking for the face'
            lateral = face_correction(face.right_cm, FACE_CENTER_TOLERANCE_CM)
            forward = face_correction(face.distance_cm - WALL_ENTRY_FACE_DISTANCE_CM, FACE_DISTANCE_TOLERANCE_CM)
            vertical = face_correction(-face.down_cm, FACE_CENTER_TOLERANCE_CM)
            if vertical < 0 and tof <= MIN_FLIGHT_TOF:
                return STOP, False, 'Insufficient clearance to center face - hover'
            if lateral or forward or vertical:
                return (lateral, forward, vertical, 0), False, (
                    f'Aligning face | {face.distance_cm:.0f}/{WALL_ENTRY_FACE_DISTANCE_CM:g} cm')
            self.step = 'climb'
            self.started = now

        if self.step == 'climb':
            if self.started is None:
                self.started = now
            if now - self.started >= BOARD_CLIMB_TIMEOUT_SECONDS:
                return STOP, False, 'Board climb timed out - hover'
            vertical = self.vertical_velocity(BOARD_FLIGHT_HEIGHT_CM - tof)
            if vertical > 0:
                return (0, 0, vertical, 0), False, f'Climbing | ToF {tof:.0f}/{BOARD_FLIGHT_HEIGHT_CM:g} cm'
            self.cross_barometer_cm = self.altitude.barometer_cm
            self.step = 'cross'

        if self.step == 'cross':
            if self.cross_barometer_cm is None:
                if tof < BOARD_FLIGHT_HEIGHT_CM - BOARD_HEIGHT_TOLERANCE_CM:
                    return STOP, False, f'Position at crossing height | ToF {tof:.0f}/{BOARD_FLIGHT_HEIGHT_CM:g} cm'
                self.cross_barometer_cm = self.altitude.barometer_cm
            if self.cross_last_update is not None:
                self.cross_elapsed += now - self.cross_last_update
            self.cross_last_update = now
            if self.cross_elapsed < BOARD_CROSS_SECONDS:
                # Hold the altitude reached at the start without reacting to the surface below.
                vertical = self.vertical_velocity(self.cross_barometer_cm - self.altitude.barometer_cm)
                return (0, BOARD_CROSS_SPEED, vertical, 0), False, (
                    f'Crossing board | {self.cross_elapsed:.1f}/{BOARD_CROSS_SECONDS:g} s')
            self.step = 'seek_entry'
            return STOP, False, f'Crossing complete | Seeking ArUco ID {WALL_ENTRY_MARKER_ID}'

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, WALL_ENTRY_MARKER_ID, now)
        if self.step == 'align_entry':
            return self.align_entry(frame, detection, tof, now)
        pose, _, ids = detection
        if pose is not None or (ids is not None and WALL_ENTRY_MARKER_ID in ids):
            self.step = 'align_entry'
            self.alignment.reset()
            return STOP, False, f'ArUco ID {WALL_ENTRY_MARKER_ID} acquired | Braking'

        vertical = min(0, self.vertical_velocity(MIN_FLIGHT_TOF + BOARD_HEIGHT_TOLERANCE_CM - tof))
        action = 'Descending' if vertical else 'Hovering at clearance limit'
        return (0, 0, vertical, 0), False, f'{action} | Seeking ArUco ID {WALL_ENTRY_MARKER_ID} | ToF {tof:.0f} cm'

    def align_entry(self, frame, detection, tof, now):
        if self.doll_vote is not None:
            _, corners, ids = detection
            marker = None
            if ids is not None:
                marker = next((points for marker_id, points in zip(ids.flat, corners)
                               if marker_id == WALL_ENTRY_MARKER_ID), None)
            self.doll_vote.update(frame, marker, now)
        command, aligned, status = align_marker(
            frame, WALL_ENTRY_MARKER_ID, detection, self.aruco_vision, self.alignment)
        if command[2] < 0 and tof <= MIN_FLIGHT_TOF:
            command = (command[0], command[1], 0, command[3])
            status += ' | Descent held for clearance'
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        ready = self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES
        if self.doll_vote is not None:
            if self.doll_vote.route is None:
                return command, False, f'{status} | Doll vote {self.doll_vote.counter:+d}'
            status += f' | Route {self.doll_vote.route} ({self.doll_vote.counter:+d})'
        return command, ready, status

    @staticmethod
    def vertical_velocity(error):
        if abs(error) <= BOARD_HEIGHT_TOLERANCE_CM:
            return 0
        speed = error * BOARD_HEIGHT_KP
        return round(max(-BOARD_VERTICAL_SPEED_LIMIT, min(BOARD_VERTICAL_SPEED_LIMIT, speed)))
