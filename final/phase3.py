"""Phase 3: back away from the wall exit marker and turn right."""
from math import isfinite

import cv2

from .aruco_alignment import AlignController, STOP, align_marker, marker_plane
from .config import (
    MIN_FLIGHT_TOF, WALL_EXIT_BACKOFF_DISTANCE_CM, WALL_EXIT_BACKOFF_HEIGHT_CM,
    WALL_EXIT_BACKOFF_SPEED, WALL_EXIT_BACKOFF_TIMEOUT_SECONDS, WALL_EXIT_MARKER_ID,
    WALL_EXIT_TURN_DEGREES, WALL_EXIT_TURN_SPEED_LIMIT, WALL_EXIT_TURN_TIMEOUT_SECONDS,
    WALL_EXIT_TURN_TOLERANCE_DEG,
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
        self.turn_started = None
        self.turn_target = None
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.altitude.reset_reference_samples()
        self.alignment.reset()

    def resume(self, now, paused_since):
        self.reset_tracking()
        if paused_since is not None:
            if self.started is not None:
                self.started += now - paused_since
            if self.turn_started is not None:
                self.turn_started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)
        if not self.telemetry_fresh(now):
            return STOP, False, 'Waiting for Phase 3 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        height = self.altitude.height if self.altitude.height - tof > MIN_FLIGHT_TOF else tof
        status = f'Height {height:.0f}/{WALL_EXIT_BACKOFF_HEIGHT_CM:g} cm | ToF {tof:.0f} cm'
        vertical = altitude_velocity(WALL_EXIT_BACKOFF_HEIGHT_CM, height)
        if tof <= MIN_FLIGHT_TOF:
            return (0, 0, max(0, vertical), 0), False, f'Clearance below reverse path too low | {status}'
        if self.step == 'turn_right':
            return self.turn_right(now, vertical)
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
            return (0, 0, vertical, 0), False, f'{marker_status} | {status}'
        _, distance = plane
        if distance > WALL_EXIT_BACKOFF_DISTANCE_CM:
            self.step = 'turn_right'
            return STOP, False, f'Exit marker range {distance:.0f} cm | Braking before right turn'
        reverse = -min(WALL_EXIT_BACKOFF_SPEED, max(8, round((WALL_EXIT_BACKOFF_DISTANCE_CM - distance) * 0.5)))
        return (command[0], 0 if vertical else reverse, vertical, command[3]), False, (
            f'Backoff ID {WALL_EXIT_MARKER_ID} | {distance:.0f}/{WALL_EXIT_BACKOFF_DISTANCE_CM:g} cm | {status}')

    def turn_right(self, now, vertical):
        if self.turn_started is None:
            self.turn_started = now
        if now - self.turn_started >= WALL_EXIT_TURN_TIMEOUT_SECONDS:
            return STOP, False, 'Right turn timed out - hover'
        try:
            yaw = float(self.altitude.packet['yaw'])
        except (KeyError, TypeError, ValueError, OverflowError):
            yaw = float('nan')
        if not isfinite(yaw):
            return (0, 0, vertical, 0), False, 'Waiting for yaw telemetry'
        if self.turn_target is None:
            self.turn_target = yaw + WALL_EXIT_TURN_DEGREES
        error = (self.turn_target - yaw + 180) % 360 - 180
        if abs(error) <= WALL_EXIT_TURN_TOLERANCE_DEG and not vertical:
            return STOP, True, 'Right turn complete | Entering Phase 4'
        speed = 0 if abs(error) <= WALL_EXIT_TURN_TOLERANCE_DEG else round(
            max(-WALL_EXIT_TURN_SPEED_LIMIT, min(WALL_EXIT_TURN_SPEED_LIMIT, error * 0.65)))
        return (0, 0, vertical, speed), False, f'Turning right | Yaw error {error:+.0f} deg'
