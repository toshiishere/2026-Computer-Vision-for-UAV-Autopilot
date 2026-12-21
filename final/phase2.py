"""Phase 2: follow the mapped tree junctions from the entry marker to the exit."""
from math import isfinite
from time import monotonic

import cv2

from .aruco_alignment import AlignController, STOP, align_marker
from .config import (
    ARUCO_ALIGN_HOLD_FRAMES, MIN_FLIGHT_TOF, PHASE2_ARUCO_ALIGNMENT_DISTANCE_CM, TOF_MAX_GAP,
    TOF_MAX_VALID, WALL_ENTRY_ALIGN_HOLD_FRAMES, WALL_ENTRY_MARKER_ID, WALL_EXIT_MARKER_ID,
)
from .tree_route import ChristmasFollower, JUNCTION_SIGNATURES


class Phase2:
    def __init__(self, aruco_vision, route):
        self.aruco_vision = aruco_vision
        self.follower = ChristmasFollower(route)
        self.alignment = AlignController()
        self.reset()

    def select_route(self, route):
        if self.follower.route != route:
            self.follower.select_route(route)

    def reset(self, stage='align_entry'):
        self.step = stage
        self.reset_alignment()
        self.follower.reset()
        self.state_packet = None
        self.state_time = None
        self.aruco_ms = self.line_ms = 0.0
        self.aruco_vision.recent.clear()

    def update(self, frame, now):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marker_id = WALL_ENTRY_MARKER_ID if self.step == 'align_entry' else WALL_EXIT_MARKER_ID
        started = monotonic()
        detection = self.aruco_vision.detect(gray, marker_id, now)
        self.aruco_ms = (monotonic() - started) * 1000
        self.line_ms = 0.0
        if self.step == 'follow_wall' and self.follower.approaching_exit and detection[0] is not None:
            self.step = 'align_exit'
            self.reset_alignment()

        if self.step in ('seek_line', 'follow_wall'):
            started = monotonic()
            mask = self.aruco_vision.line_mask(frame.shape, now)
            command = self.follower.follow_line(frame, mask, gray, now)
            self.aruco_vision.draw_exclusions(frame)
            self.line_ms = (monotonic() - started) * 1000
            leg = self.follower.plan.legs[self.follower.leg_index]
            junctions = self.follower.recognized_junctions
            seen = ''
            if junctions:
                junction_id = junctions[0][0]
                name = JUNCTION_SIGNATURES[junction_id][0]
                seen = f' | Seen {junction_id} {name}'
            if not self.follower.has_line:
                recovery = self.follower.recovery_status
                return command, False, f'{recovery} | Next {leg.end}{seen}'
            self.step = 'follow_wall'
            return command, False, f'{self.follower.route} | Next {leg.end}{seen}'

        command, aligned, status = align_marker(
            frame, marker_id, detection, self.aruco_vision, self.alignment,
            target_distance=PHASE2_ARUCO_ALIGNMENT_DISTANCE_CM)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        hold_frames = WALL_ENTRY_ALIGN_HOLD_FRAMES if marker_id == WALL_ENTRY_MARKER_ID else ARUCO_ALIGN_HOLD_FRAMES
        if self.aligned_frames >= hold_frames:
            self.reset_alignment()
            if self.step == 'align_exit':
                return STOP, True, f'Aligned with exit marker {marker_id}'
            self.step = 'seek_line'
            return STOP, False, f'Aligned with entry marker {marker_id}'
        return command, False, status

    def reset_alignment(self):
        self.aligned_frames = 0
        self.alignment.reset()
        self.follower.clear_junction()

    def check_telemetry(self, packet, now, command):
        if self.step not in ('align_entry', 'follow_wall'):
            return command
        if packet is not self.state_packet:
            self.state_packet, self.state_time = packet, now
        if command[2] < 0:
            try:
                tof = float(packet['tof'])
            except (KeyError, TypeError, ValueError):
                tof = float('nan')
            if (not isfinite(tof) or not MIN_FLIGHT_TOF < tof <= TOF_MAX_VALID
                    or self.state_time is None or now - self.state_time > TOF_MAX_GAP):
                return STOP
        return command
