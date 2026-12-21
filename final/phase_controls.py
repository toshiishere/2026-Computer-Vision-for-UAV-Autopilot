"""Clickable phase and stage selection for the flight window."""
import cv2
import numpy as np

from .config import LOW_FLIGHT_HEIGHT_CM, WALL_EXIT_BACKOFF_HEIGHT_CM


PHASE_STAGES = (
    ('Phase 1 - Board', (
        ('align_face', 'Align with face'),
        ('climb', 'Climb'),
        ('cross', 'Cross board'),
        ('seek_entry', 'Descend to find marker'),
        ('approach_entry', 'Approach ID 1 for doll vote'),
        ('find_doll', 'Back up to find doll'),
        ('align_entry', 'Align entry marker'),
    )),
    ('Phase 2 - Wall', (
        ('align_entry', 'Align entry marker'),
        ('seek_line', 'Find wall line'),
        ('follow_wall', 'Follow line'),
        ('align_exit', 'Align exit marker'),
    )),
    ('Phase 3 - Table', (
        ('reach_backoff_height', f'Reach {WALL_EXIT_BACKOFF_HEIGHT_CM:g} cm'),
        ('back_off', 'Back away from exit marker'),
        ('descend_before_turn', 'Descend before turn'),
        ('turn_right', 'Turn right 90 degrees'),
        ('align_under_board', 'Find and align marker'),
    )),
    ('Phase 4 - Landing', (
        ('align_under_board', 'Align under-board marker'),
        ('descend_under_board', f'Descend to {LOW_FLIGHT_HEIGHT_CM:g} cm'),
        ('pass_under_board', 'Pass under board'),
        ('climb', 'Climb to 150 cm'),
        ('align_landing', 'Align landing marker'),
    )),
)


class PhaseControls:
    def __init__(self):
        self.buttons = []
        self.selection = None

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        for (left, top, right, bottom), selection in self.buttons:
            if left <= x < right and top <= y < bottom:
                self.selection = selection
                return

    def take_selection(self):
        selection, self.selection = self.selection, None
        return selection

    def draw(self, frame, phase_index, stage):
        height, width = frame.shape[:2]
        panel_height = 58 + sum(29 * (len(stages) + 1) + 6 for _, stages in PHASE_STAGES)
        display = np.zeros((max(height, panel_height), width + 244, 3), dtype=np.uint8)
        display[:height, :width] = frame
        display[:, width:] = (26, 26, 30)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(display, 'Manual transition', (width + 12, 24), font, 0.58, (240, 240, 240), 1)
        cv2.putText(display, 'Click, then press Enter', (width + 12, 46), font, 0.46, (190, 190, 190), 1)
        self.buttons.clear()
        y = 58
        for index, (phase_label, stages) in enumerate(PHASE_STAGES):
            for stage_id, label in ((None, phase_label), *stages):
                left = width + (12 if stage_id is None else 23)
                right = width + 232
                rect = left, y, right, y + 25
                active = index == phase_index and (stage_id is None or stage_id == stage)
                color = (96, 69, 36) if active else (54, 51, 56) if stage_id is None else (38, 37, 43)
                cv2.rectangle(display, (left, y), (right - 1, y + 24), color, -1)
                cv2.putText(display, label, (left + 8, y + 17), font, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
                self.buttons.append((rect, (index, stage_id, label)))
                y += 29
            y += 6
        return display
