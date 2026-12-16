"""Phase 1: Board crossing. Detect a face and climb over the first board."""
from .aruco_alignment import STOP


class Phase1:
    def reset(self):
        """Prepare this phase for a new run."""

    def update(self, frame, now):
        """Return the RC command, completion flag, and display status."""
        return STOP, False, 'Phase 1: board crossing is not implemented - hover'
