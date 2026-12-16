"""Phase 4: align with the landing marker and report readiness to land."""
import cv2

from .aruco_alignment import AlignController, align_marker

from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, LANDING_ALIGNMENT_DISTANCE_CM, LANDING_MARKER_ID,
)


class Phase4:
    def __init__(self, aruco_vision):
        self.aruco_vision = aruco_vision
        self.alignment = AlignController()
        self.reset()

    def reset(self):
        self.aligned_frames = 0
        self.alignment.reset()

    def update(self, frame, now):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, LANDING_MARKER_ID, now)
        command, aligned, status = align_marker(
            frame, LANDING_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=LANDING_ALIGNMENT_DISTANCE_CM)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        return command, self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES, status


in phase 4, after aligned with face in phase 3, it should turn right for 90 degree and decend until 50 center from the ground. then go through and below the board, then get its height again(with max of 150 cm from ground). during escalating, it should see two aruco with ID 3. then depending on the DEFAULT_ROUTE, which should be inter-phase variable, it would decide its landing direction. if snorlax it should align with the left aruco, while ginger to align with the right aruco.