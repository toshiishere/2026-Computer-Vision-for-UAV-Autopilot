"""Phase 3: face detection for the table crossing."""
from .aruco_alignment import STOP
from .cas import FaceDistance


class Phase3:
    def __init__(self, face_distance: FaceDistance):
        self.face_distance = face_distance

    def reset(self):
        """Prepare this phase for a new run."""

    def update(self, frame, now):
        face = self.face_distance.detect(frame)
        status = 'Searching for face' if face is None else f'Face distance {face.distance_cm:.0f} cm'
        return STOP, False, f'{status} | Table crossing pending - hover'
