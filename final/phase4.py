"""Phase 4: Final landing. Turn, fly under the board, and land on the side indicated by the doll."""
from .aruco_alignment import STOP


class Phase4:
    def reset(self):
        """Prepare this phase for a new run."""

    def update(self, frame, now):
        """Return the RC command, completion flag, and display status."""
        return STOP, False, 'Phase 4: final landing is not implemented - hover'
