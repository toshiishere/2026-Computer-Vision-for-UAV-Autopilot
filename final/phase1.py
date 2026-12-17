"""Phase 1: center the face, cross the board, and align at the wall entry."""
import cv2

from .aruco_alignment import AlignController, STOP, align_marker
from .cas import FaceDistance, face_correction
from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, BOARD_CLEAR_PACKETS, BOARD_CLIMB_FORWARD_SPEED, BOARD_CROSS_SPEED,
    BOARD_CROSS_TIMEOUT_SECONDS, BOARD_FLIGHT_HEIGHT_CM, BOARD_FLOOR_TOLERANCE_CM,
    BOARD_HEIGHT_CM, BOARD_HEIGHT_KP, BOARD_HEIGHT_TOLERANCE_CM, BOARD_MIN_CLEARANCE_CM,
    BOARD_SURFACE_TOLERANCE_CM, BOARD_VERTICAL_SPEED_LIMIT, FACE_CENTER_TOLERANCE_CM,
    MIN_FLIGHT_TOF, WALL_ENTRY_MARKER_ID, WALL_ENTRY_SEARCH_HEIGHT_CM,
)
from .floor_telemetry import FloorTelemetry


class Phase1:
    def __init__(self, face_distance: FaceDistance, aruco_vision):
        self.face_distance = face_distance
        self.aruco_vision = aruco_vision
        self.alignment = AlignController()
        self.reset()

    def reset(self):
        self.step = 'align_face'
        self.started = None
        self.saw_board = False
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.clear_packets = 0
        self.aligned_frames = 0
        self.altitude.reset_reference_samples()
        self.alignment.reset()

    def resume(self, now, paused_since):
        self.reset_tracking()
        if self.started is not None and paused_since is not None:
            self.started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        new_sample = self.altitude.update(packet, now)

        if not self.telemetry_fresh(now):
            self.reset_tracking()
            return STOP, False, 'Waiting for Phase 1 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        height = self.altitude.height
        surface_height = height - tof
        sees_floor = abs(surface_height) <= BOARD_FLOOR_TOLERANCE_CM
        sees_board = abs(surface_height - BOARD_HEIGHT_CM) <= BOARD_SURFACE_TOLERANCE_CM
        if self.step == 'align_face':
            if not sees_floor:
                return STOP, False, 'Floor reference uncertain - hover'
            face = self.face_distance.detect(frame)
            if face is None:
                return STOP, False, 'Looking for the face'
            lateral = face_correction(face.right_cm, FACE_CENTER_TOLERANCE_CM)
            vertical = face_correction(-face.down_cm, FACE_CENTER_TOLERANCE_CM)
            if vertical < 0 and tof <= MIN_FLIGHT_TOF:
                return STOP, False, 'Insufficient clearance to center face - hover'
            if lateral or vertical:
                return (lateral, 0, vertical, 0), False, 'Centering face'
            self.step = 'climb'
            self.started = now

        if self.step == 'seek_entry':
            if not sees_floor:
                self.reset_tracking()
                return STOP, False, 'Floor clearance uncertain - hover'
            return self.seek_entry(frame, now, tof)

        if now - self.started >= BOARD_CROSS_TIMEOUT_SECONDS:
            return STOP, False, 'Board crossing timed out - hover'

        if new_sample and sees_board:
            # A thin board may be visible to the downward sensor for only one packet.
            self.saw_board = True
        if self.step == 'climb':
            if not sees_floor and not sees_board:
                return STOP, False, 'Surface below uncertain - hover'
            vertical = self.vertical_velocity(BOARD_FLIGHT_HEIGHT_CM - height)
            if sees_board:
                vertical = max(0, vertical)
            if vertical:
                forward = min(BOARD_CLIMB_FORWARD_SPEED, max(0, vertical)) if sees_floor else 0
                return (0, forward, vertical, 0), False, f'Reaching {BOARD_FLIGHT_HEIGHT_CM:g} cm | Height {height:.0f} cm'
            self.step = 'cross'

        return self.cross_board(height, tof, sees_floor, sees_board, new_sample)

    def cross_board(self, height, tof, sees_floor, sees_board, new_sample):
        target_height = BOARD_FLIGHT_HEIGHT_CM
        if sees_board:
            clearance_target = height - tof + BOARD_MIN_CLEARANCE_CM + BOARD_HEIGHT_TOLERANCE_CM
            target_height = max(target_height, clearance_target)
        vertical = self.vertical_velocity(target_height - height)
        enough_height = height >= BOARD_FLIGHT_HEIGHT_CM - BOARD_HEIGHT_TOLERANCE_CM
        enough_clearance = tof >= BOARD_MIN_CLEARANCE_CM
        can_advance = enough_height and enough_clearance and (sees_floor or sees_board)

        if not can_advance or not sees_floor:
            self.clear_packets = 0
        elif new_sample and self.saw_board:
            self.clear_packets += 1
        if self.clear_packets >= BOARD_CLEAR_PACKETS:
            self.step = 'seek_entry'
            return STOP, False, f'Board cleared | Seeking ArUco ID {WALL_ENTRY_MARKER_ID}'

        forward = BOARD_CROSS_SPEED if can_advance else 0
        if not enough_clearance:
            vertical = max(0, vertical)
        if not sees_floor and not sees_board:
            vertical = 0
        status = f'Crossing board | Height {height:.0f}/{BOARD_FLIGHT_HEIGHT_CM:g} cm | ToF {tof:.0f} cm'
        return (0, forward, vertical, 0), False, status

    def seek_entry(self, frame, now, height):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, WALL_ENTRY_MARKER_ID, now)
        command, aligned, status = align_marker(
            frame, WALL_ENTRY_MARKER_ID, detection, self.aruco_vision, self.alignment)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if detection[0] is not None:
            return command, self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES, status

        vertical = min(0, self.vertical_velocity(WALL_ENTRY_SEARCH_HEIGHT_CM - height))
        action = 'Descending' if vertical else 'Hovering'
        return (0, 0, vertical, 0), False, f'{action} | Seeking ArUco ID {WALL_ENTRY_MARKER_ID} | Height {height:.0f} cm'

    @staticmethod
    def vertical_velocity(error):
        if abs(error) <= BOARD_HEIGHT_TOLERANCE_CM:
            return 0
        speed = error * BOARD_HEIGHT_KP
        return round(max(-BOARD_VERTICAL_SPEED_LIMIT, min(BOARD_VERTICAL_SPEED_LIMIT, speed)))
