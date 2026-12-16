"""Phase 1: approach the face, climb above it, and align at the wall entry."""
import cv2

from .aruco_alignment import AlignController, STOP, align_marker
from .cas import FaceDistance

from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, FACE_APPROACH_KP, FACE_APPROACH_MAX_SPEED, FACE_CENTER_TOLERANCE_CM,
    FACE_CLEARANCE_CM, FACE_CLIMB_SPEED, FACE_CLIMB_TIMEOUT_SECONDS, FACE_DISTANCE_TOLERANCE_CM,
    FACE_HOLD_FRAMES, FACE_TARGET_DISTANCE_CM, WALL_ENTRY_MARKER_ID,
)


def face_correction(error, tolerance):
    if abs(error) <= tolerance:
        return 0
    return round(max(-FACE_APPROACH_MAX_SPEED, min(FACE_APPROACH_MAX_SPEED, error * FACE_APPROACH_KP)))


class Phase1:
    def __init__(self, face_distance: FaceDistance, aruco_vision):
        self.face_distance = face_distance
        self.aruco_vision = aruco_vision
        self.alignment = AlignController()
        self.reset()

    def reset(self):
        self.step = 'approach_face'
        self.climb_started = None
        self.reset_tracking()

    def reset_tracking(self):
        self.face_hold_frames = 0
        self.aligned_frames = 0
        self.alignment.reset()

    def update(self, frame, now):
        if self.step == 'align_entry':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detection = self.aruco_vision.detect(gray, WALL_ENTRY_MARKER_ID, now)
            command, aligned, status = align_marker(
                frame, WALL_ENTRY_MARKER_ID, detection, self.aruco_vision, self.alignment)
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
            return command, self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES, status

        face = self.face_distance.detect(frame)
        if face is None:
            self.face_hold_frames = 0
            return STOP, False, 'Face missing - hover'
        if self.step == 'climb_above_face':
            if face.top_down_cm >= FACE_CLEARANCE_CM:
                self.step = 'align_entry'
                return STOP, False, f'Above face | Seeking ArUco ID {WALL_ENTRY_MARKER_ID}'
            if now - self.climb_started >= FACE_CLIMB_TIMEOUT_SECONDS:
                return STOP, False, 'Face climb timed out - hover'
            return (0, 0, FACE_CLIMB_SPEED, 0), False, 'Climbing above the face'

        command = (face_correction(face.right_cm, FACE_CENTER_TOLERANCE_CM),
                   face_correction(face.distance_cm - FACE_TARGET_DISTANCE_CM, FACE_DISTANCE_TOLERANCE_CM),
                   face_correction(-face.down_cm, FACE_CENTER_TOLERANCE_CM), 0)
        self.face_hold_frames = self.face_hold_frames + 1 if command == STOP else 0
        if self.face_hold_frames >= FACE_HOLD_FRAMES:
            self.step = 'climb_above_face'
            self.climb_started = now
        return command, False, f'Face distance {face.distance_cm:.0f}/{FACE_TARGET_DISTANCE_CM:g} cm'
