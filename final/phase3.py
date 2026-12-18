"""Phase 3: back away from the wall exit marker, turn right, then reverse again."""
import cv2

from .aruco_alignment import AlignController, STOP, align_marker, marker_plane
from .config import (
    MIN_FLIGHT_TOF, WALL_EXIT_BACKOFF_DISTANCE_CM, WALL_EXIT_BACKOFF_HEIGHT_CM,
    WALL_EXIT_BACKOFF_SPEED, WALL_EXIT_BACKOFF_TIMEOUT_SECONDS, WALL_EXIT_MARKER_ID,
    WALL_EXIT_POST_TURN_BACKOFF_CM, WALL_EXIT_TURN_DEGREES,
)
from .floor_telemetry import FloorTelemetry, altitude_velocity


class Phase3:
    def __init__(self, aruco_vision):
        self.aruco_vision = aruco_vision
        self.alignment = AlignController()
        self.reset()

    def reset(self, stage='reach_backoff_height'):
        self.step = stage
        self.started = None
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.altitude.reset_reference_samples()
        self.alignment.reset()
        self.turn_ready = False
        self.reverse_ready = False

    def finish_turn(self, succeeded):
        self.step = 'reverse_after_turn' if succeeded else 'turn_failed'
        self.turn_ready = False
        self.altitude.sample_time = None

    def finish_reverse(self, succeeded):
        self.step = 'reverse_complete' if succeeded else 'reverse_failed'
        self.reverse_ready = False

    def resume(self, now, paused_since):
        self.reset_tracking()
        if self.started is not None and paused_since is not None:
            self.started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        self.turn_ready = False
        self.reverse_ready = False
        if self.step == 'turn_failed':
            return STOP, False, 'Right turn not confirmed | Hover'
        if self.step == 'reverse_failed':
            return STOP, False, 'Post-turn reverse not confirmed | Hover'
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)
        if not self.telemetry_fresh(now):
            return STOP, False, 'Waiting for Phase 3 telemetry - hover'
        if self.step == 'reverse_complete':
            return STOP, True, 'Post-turn reverse complete | Entering Phase 4'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        height = self.altitude.height if self.altitude.height - tof > MIN_FLIGHT_TOF else tof
        status = f'Height {height:.0f}/{WALL_EXIT_BACKOFF_HEIGHT_CM:g} cm | ToF {tof:.0f} cm'
        vertical = (altitude_velocity(WALL_EXIT_BACKOFF_HEIGHT_CM, height)
                    if self.step == 'reach_backoff_height' else 0)
        if tof <= MIN_FLIGHT_TOF:
            return (0, 0, max(0, vertical), 0), False, f'Clearance below reverse path too low | {status}'
        if self.step == 'turn_right':
            self.turn_ready = True
            return STOP, False, f'Right turn ready | {WALL_EXIT_TURN_DEGREES} deg'
        if self.step == 'reverse_after_turn':
            self.reverse_ready = True
            return STOP, False, f'Post-turn reverse ready | {WALL_EXIT_POST_TURN_BACKOFF_CM} cm'
        if self.step == 'reach_backoff_height' and vertical:
            return (0, 0, vertical, 0), False, f'Reaching backoff height | {status}'

        self.step = 'back_off'
        if self.started is None:
            self.started = now
        if now - self.started >= WALL_EXIT_BACKOFF_TIMEOUT_SECONDS:
            return STOP, False, 'Phase 3 backoff timed out - hover'

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, WALL_EXIT_MARKER_ID, now)
        plane = marker_plane(detection[0])
        command, _, marker_status = align_marker(
            frame, WALL_EXIT_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=None, target_y=None)
        if plane is None:
            return STOP, False, f'{marker_status} | {status}'
        _, distance = plane
        if distance > WALL_EXIT_BACKOFF_DISTANCE_CM:
            self.step = 'turn_right'
            return STOP, False, f'Exit marker range {distance:.0f} cm | Braking before right turn'
        reverse = -min(WALL_EXIT_BACKOFF_SPEED, max(8, round((WALL_EXIT_BACKOFF_DISTANCE_CM - distance) * 0.5)))
        return (command[0], reverse, 0, command[3]), False, (
            f'Backoff ID {WALL_EXIT_MARKER_ID} | {distance:.0f}/{WALL_EXIT_BACKOFF_DISTANCE_CM:g} cm | {status}')
