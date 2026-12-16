"""Phase 3: Table crossing. Back over the table and descend after detecting a face."""
from .aruco_alignment import STOP


class Phase3:
    def reset(self):
        """Prepare this phase for a new run."""

    def update(self, frame, now):
        """Return the RC command, completion flag, and display status."""
        return STOP, False, 'Phase 3: table crossing is not implemented - hover'
