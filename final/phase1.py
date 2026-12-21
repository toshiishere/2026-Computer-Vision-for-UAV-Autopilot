"""Phase 1: center the face, cross the board, and align at the wall entry."""
from collections import deque
from statistics import median

import cv2

from .aruco_alignment import AlignController, AlignmentPID, STOP, align_marker, marker_plane
from .cas import FaceDistance, face_correction
from .config import (
    ARUCO_ALIGN_POSITION_DEADBAND,
    BOARD_CLIMB_TIMEOUT_SECONDS, BOARD_CROSS_SPEED, BOARD_CROSS_TIMEOUT_SECONDS,
    BOARD_FLIGHT_HEIGHT_CM, BOARD_HEIGHT_KP, BOARD_HEIGHT_TOLERANCE_CM, BOARD_VERTICAL_SPEED_LIMIT,
    FACE_APPROACH_MAX_SPEED, FACE_CENTER_TOLERANCE_CM, FACE_DISTANCE_TOLERANCE_CM,
    MIN_FLIGHT_TOF, WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS, WALL_ENTRY_ALIGN_GAINS,
    WALL_ENTRY_ALIGN_HOLD_FRAMES,
    WALL_ENTRY_DOLL_SEARCH_DISTANCE_CM, WALL_ENTRY_DOLL_VOTE_THRESHOLD, WALL_ENTRY_FINAL_ALIGN_DISTANCE_CM,
    WALL_ENTRY_FACE_DISTANCE_CM, WALL_ENTRY_FACE_HEIGHT_CM, WALL_ENTRY_FACE_HEIGHT_PID_GAINS,
    WALL_ENTRY_FACE_HEIGHT_TOLERANCE_CM, WALL_ENTRY_FACE_MEDIAN_FRAMES,
    WALL_ENTRY_FACE_PID_DERIVATIVE_FILTER_SECONDS, WALL_ENTRY_FACE_PID_GAINS,
    WALL_ENTRY_FACE_PID_INTEGRAL_LIMIT, WALL_ENTRY_FACE_SCALE,
    WALL_ENTRY_MARKER_ID, WALL_ENTRY_RECOVERY_BACK_SPEED, WALL_ENTRY_RECOVERY_DOWN_SPEED,
)
from .floor_telemetry import FloorTelemetry


class Phase1:
    def __init__(self, face_distance: FaceDistance, aruco_vision, doll_vote=None):
        self.face_distance = face_distance
        self.aruco_vision = aruco_vision
        self.doll_vote = doll_vote
        self.alignment = AlignController(WALL_ENTRY_ALIGN_GAINS, WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS)
        self.face_distances = deque(maxlen=WALL_ENTRY_FACE_MEDIAN_FRAMES)
        self.face_distance_pid = AlignmentPID(
            *WALL_ENTRY_FACE_PID_GAINS,
            derivative_filter_seconds=WALL_ENTRY_FACE_PID_DERIVATIVE_FILTER_SECONDS,
            integral_limit=WALL_ENTRY_FACE_PID_INTEGRAL_LIMIT,
        )
        self.face_height_pid = AlignmentPID(
            *WALL_ENTRY_FACE_HEIGHT_PID_GAINS,
            derivative_filter_seconds=WALL_ENTRY_FACE_PID_DERIVATIVE_FILTER_SECONDS,
            integral_limit=WALL_ENTRY_FACE_PID_INTEGRAL_LIMIT,
        )
        self.active_face_pids = set()
        self.reset()

    def reset(self, stage='align_face'):
        self.step = stage
        self.started = None
        self.cross_started = None
        self.cross_barometer_cm = None
        self.selected_doll_route = None
        self.altitude = FloorTelemetry()
        self.reset_tracking()

    def reset_tracking(self):
        self.recovering_entry = False
        self.aligned_frames = 0
        self.face_distances.clear()
        self.active_face_pids.clear()
        self.altitude.reset_reference_samples()
        self.alignment.reset()
        if self.doll_vote is not None and self.selected_doll_route is None:
            self.doll_vote.reset()

    @property
    def doll_route(self):
        if self.doll_vote is None:
            return None
        return self.doll_vote.forced_route or self.selected_doll_route

    def resume(self, now, paused_since):
        self.reset_tracking()
        if paused_since is not None:
            if self.started is not None:
                self.started += now - paused_since
            if self.cross_started is not None:
                self.cross_started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def update(self, frame, now, packet):
        self.recovering_entry = False
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        self.altitude.update(packet, now)

        if not self.telemetry_fresh(now):
            self.reset_tracking()
            return STOP, False, 'Waiting for Phase 1 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        tof = self.altitude.tof
        if self.step == 'align_face':
            face = self.face_distance.detect(frame)
            if face is None:
                self.face_distances.clear()
                self.active_face_pids.clear()
                return STOP, False, 'Looking for the face'
            self.face_distances.append(face.distance_cm)
            if len(self.face_distances) < WALL_ENTRY_FACE_MEDIAN_FRAMES:
                return STOP, False, f'Measuring face | {len(self.face_distances)}/{WALL_ENTRY_FACE_MEDIAN_FRAMES} frames'
            distance = median(self.face_distances) * WALL_ENTRY_FACE_SCALE
            distance_error = distance - WALL_ENTRY_FACE_DISTANCE_CM
            height_error = WALL_ENTRY_FACE_HEIGHT_CM - tof
            lateral = face_correction(face.right_cm * WALL_ENTRY_FACE_SCALE, FACE_CENTER_TOLERANCE_CM)
            forward = self.face_pid_speed(self.face_distance_pid, distance_error, FACE_DISTANCE_TOLERANCE_CM, now)
            vertical = self.face_pid_speed(self.face_height_pid, height_error, WALL_ENTRY_FACE_HEIGHT_TOLERANCE_CM, now)
            if vertical < 0 and tof <= MIN_FLIGHT_TOF:
                self.active_face_pids.discard(self.face_height_pid)
                vertical = 0
            if (lateral or abs(distance_error) > FACE_DISTANCE_TOLERANCE_CM
                    or abs(height_error) > WALL_ENTRY_FACE_HEIGHT_TOLERANCE_CM):
                return (lateral, forward, vertical, 0), False, (
                    f'Aligning face | {distance:.0f}/{WALL_ENTRY_FACE_DISTANCE_CM:g} cm'
                    f' | ToF {tof:.0f}/{WALL_ENTRY_FACE_HEIGHT_CM:g} cm')
            self.step = 'climb'
            self.started = now

        if self.step == 'climb':
            if self.started is None:
                self.started = now
            if now - self.started >= BOARD_CLIMB_TIMEOUT_SECONDS:
                return STOP, False, 'Board climb timed out - hover'
            vertical = self.vertical_velocity(BOARD_FLIGHT_HEIGHT_CM - tof)
            if vertical > 0:
                return (0, 0, vertical, 0), False, f'Climbing | ToF {tof:.0f}/{BOARD_FLIGHT_HEIGHT_CM:g} cm'
            self.cross_barometer_cm = self.altitude.barometer_cm
            self.step = 'cross'

        if self.step == 'cross':
            if self.cross_barometer_cm is None:
                if tof < BOARD_FLIGHT_HEIGHT_CM - BOARD_HEIGHT_TOLERANCE_CM:
                    return STOP, False, f'Position at crossing height | ToF {tof:.0f}/{BOARD_FLIGHT_HEIGHT_CM:g} cm'
                self.cross_barometer_cm = self.altitude.barometer_cm
            if self.cross_started is None:
                self.cross_started = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = self.aruco_vision.detect(gray, WALL_ENTRY_MARKER_ID, now)
        if self.step in ('approach_entry', 'find_doll', 'align_entry'):
            return self.align_entry(frame, detection, tof, now)
        pose, _, ids = detection
        if pose is not None or (ids is not None and WALL_ENTRY_MARKER_ID in ids):
            self.step = 'approach_entry'
            self.alignment.reset()
            return STOP, False, f'ArUco ID {WALL_ENTRY_MARKER_ID} acquired | Braking'

        if self.step == 'cross':
            if now - self.cross_started >= BOARD_CROSS_TIMEOUT_SECONDS:
                self.step = 'seek_entry'
                return self.recover_entry_marker(tof)
            vertical = self.vertical_velocity(self.cross_barometer_cm - self.altitude.barometer_cm)
            return (0, BOARD_CROSS_SPEED, vertical, 0), False, (
                f'Crossing board | Seeking ArUco ID {WALL_ENTRY_MARKER_ID}')

        return self.recover_entry_marker(tof)

    def face_pid_speed(self, pid, error, tolerance, now):
        if abs(error) <= tolerance:
            self.active_face_pids.discard(pid)
            return 0
        if pid not in self.active_face_pids:
            pid.initialize(now, error)
            self.active_face_pids.add(pid)
        speed = pid.update(error, now)
        return round(max(-FACE_APPROACH_MAX_SPEED, min(FACE_APPROACH_MAX_SPEED, speed)))

    def align_entry(self, frame, detection, tof, now):
        if self.doll_vote is not None and self.doll_route is None:
            _, corners, ids = detection
            marker = None
            if ids is not None:
                marker = next((points for marker_id, points in zip(ids.flat, corners)
                               if marker_id == WALL_ENTRY_MARKER_ID), None)
            self.doll_vote.update(frame, marker, now)
            if abs(self.doll_vote.counter) > WALL_ENTRY_DOLL_VOTE_THRESHOLD:
                self.selected_doll_route = self.doll_vote.route
        doll_decided = self.doll_vote is None or self.doll_route is not None
        vote_status = ''
        if self.doll_vote is not None:
            vote_status = f' | Doll vote {self.doll_vote.counter:+d}'
            if self.doll_route is not None:
                vote_status += f' | Route {self.doll_route}'

        if self.step == 'find_doll':
            if doll_decided:
                self.step = 'align_entry'
                self.alignment.reset()
                return STOP, False, f'Doll decided | Returning to ID {WALL_ENTRY_MARKER_ID}{vote_status}'
            return self.recover_entry_marker(tof, f'Finding doll under ID {WALL_ENTRY_MARKER_ID}{vote_status}')

        approaching = self.step == 'approach_entry'
        target_distance = WALL_ENTRY_DOLL_SEARCH_DISTANCE_CM if approaching else WALL_ENTRY_FINAL_ALIGN_DISTANCE_CM
        command, aligned, status = align_marker(
            frame, WALL_ENTRY_MARKER_ID, detection, self.aruco_vision, self.alignment,
            target_distance=target_distance, center_on_camera_x=approaching)
        if detection[0] is None:
            self.aligned_frames = 0
            ids = detection[2]
            if ids is not None and WALL_ENTRY_MARKER_ID in ids:
                return STOP, False, status
            return self.recover_entry_marker(tof)
        if command[2] < 0 and tof <= MIN_FLIGHT_TOF:
            command = (command[0], command[1], 0, command[3])
            status += ' | Descent held for clearance'
        if approaching:
            plane = marker_plane(detection[0])
            if plane is not None and abs(plane[1] - target_distance) <= ARUCO_ALIGN_POSITION_DEADBAND:
                self.alignment.reset()
                self.step = 'align_entry' if doll_decided else 'find_doll'
                if not doll_decided:
                    return self.recover_entry_marker(tof, f'Finding doll under ID {WALL_ENTRY_MARKER_ID}{vote_status}')
                return STOP, False, f'Doll decided | Final ID {WALL_ENTRY_MARKER_ID} alignment{vote_status}'
            return command, False, status + vote_status
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        ready = doll_decided and self.aligned_frames >= WALL_ENTRY_ALIGN_HOLD_FRAMES
        return command, ready, status + vote_status

    def recover_entry_marker(self, tof, status=None):
        status = status or f'ID {WALL_ENTRY_MARKER_ID} missing'
        if tof <= MIN_FLIGHT_TOF + BOARD_HEIGHT_TOLERANCE_CM:
            return STOP, False, f'{status} | Clearance too low for recovery'
        self.recovering_entry = True
        return (0, -WALL_ENTRY_RECOVERY_BACK_SPEED, -WALL_ENTRY_RECOVERY_DOWN_SPEED, 0), False, (
            f'{status} | Descending and backing up')

    @staticmethod
    def vertical_velocity(error):
        if abs(error) <= BOARD_HEIGHT_TOLERANCE_CM:
            return 0
        speed = error * BOARD_HEIGHT_KP
        return round(max(-BOARD_VERTICAL_SPEED_LIMIT, min(BOARD_VERTICAL_SPEED_LIMIT, speed)))
