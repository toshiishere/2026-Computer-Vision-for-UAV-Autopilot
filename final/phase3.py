"""Phase 3: reverse across the table and line up with the face."""
from .aruco_alignment import STOP
from .cas import FaceDistance, face_correction
from .config import (
    FACE_CENTER_TOLERANCE_CM, FACE_DISTANCE_TOLERANCE_CM, FACE_HOLD_FRAMES,
    MIN_FLIGHT_TOF, TABLE_CONFIRM_PACKETS, TABLE_FACE_DISTANCE_CM, TABLE_FLIGHT_HEIGHT_CM,
    TABLE_FLOOR_TOLERANCE_CM, TABLE_HEIGHT_KP, TABLE_HEIGHT_TOLERANCE_CM,
    TABLE_PHASE_TIMEOUT_SECONDS, TABLE_REVERSE_SPEED, TABLE_TOF_DROP_CM,
    TABLE_VERTICAL_SPEED_LIMIT,
)
from .floor_telemetry import FloorTelemetry


class Phase3:
    def __init__(self, face_distance: FaceDistance):
        self.face_distance = face_distance
        self.reset()

    def reset(self, stage='before_table'):
        floor_offset = self.altitude.floor_offset if stage == 'over_table' else None
        self.started = None
        self.altitude = FloorTelemetry()
        self.altitude.floor_offset = floor_offset
        self.step = stage
        self.reset_tracking()

    def reset_tracking(self):
        self.edge_packets = 0
        self.face_hold_frames = 0
        self.altitude.reset_reference_samples()

    def resume(self, now, paused_since):
        self.reset_tracking()
        if self.started is not None and paused_since is not None:
            self.started += now - paused_since

    def telemetry_fresh(self, now):
        return self.altitude.fresh(now)

    def read_telemetry(self, packet, now):
        if not self.telemetry_fresh(now):
            self.reset_tracking()
        # ID 4 is aligned over bare floor, where the barometer is anchored.
        had_reference = self.altitude.floor_offset is not None
        if not self.altitude.update(packet, now) or not had_reference:
            return

        drop = self.altitude.height - self.altitude.tof
        if self.step == 'before_table':
            self.confirm_edge(drop >= TABLE_TOF_DROP_CM, 'over_table')
        elif self.step == 'over_table':
            self.confirm_edge(abs(drop) <= TABLE_FLOOR_TOLERANCE_CM, 'after_table')

    def confirm_edge(self, matched, next_step):
        self.edge_packets = self.edge_packets + 1 if matched else 0
        if self.edge_packets >= TABLE_CONFIRM_PACKETS:
            self.step = next_step
            self.edge_packets = 0

    def update(self, frame, now, packet):
        if self.started is None:
            self.started = now
        if now - self.started >= TABLE_PHASE_TIMEOUT_SECONDS:
            return STOP, False, 'Phase 3 timed out - hover'
        self.read_telemetry(packet, now)
        if not self.telemetry_fresh(now):
            self.reset_tracking()
            return STOP, False, 'Waiting for Phase 3 telemetry - hover'
        if self.altitude.floor_offset is None:
            return STOP, False, 'Measuring floor height - hover'

        barometric_height = self.altitude.height
        tof = self.altitude.tof
        sees_floor = abs(barometric_height - tof) <= TABLE_FLOOR_TOLERANCE_CM
        # The short return over the table measures clearance above the tabletop.
        height = tof if sees_floor and self.step != 'over_table' else barometric_height
        status = f'Height {height:.0f}/{TABLE_FLIGHT_HEIGHT_CM:g} cm | ToF {tof:.0f} cm'
        if self.step in ('after_table', 'align_face') and sees_floor:
            face = self.face_distance.detect(frame)
            if face is not None:
                self.step = 'align_face'
                return self.align_face(face, height)
        if self.step == 'align_face':
            self.face_hold_frames = 0
            return STOP, False, f'Waiting for face and clear floor | {status}'

        vertical = self.vertical_velocity(TABLE_FLIGHT_HEIGHT_CM - height)
        reverse = -TABLE_REVERSE_SPEED if tof > MIN_FLIGHT_TOF else 0
        if tof <= MIN_FLIGHT_TOF:
            vertical = max(0, vertical)
        labels = {'before_table': 'Backing toward table', 'over_table': 'Crossing table',
                  'after_table': 'Backing to find face'}
        return (0, reverse, vertical, 0), False, f'{labels[self.step]} | {status}'

    def align_face(self, face, height):
        minimum_height = MIN_FLIGHT_TOF + TABLE_HEIGHT_TOLERANCE_CM
        target_height = max(minimum_height, min(TABLE_FLIGHT_HEIGHT_CM, height - face.down_cm))
        vertical = self.vertical_velocity(target_height - height)
        if vertical < 0 and self.altitude.tof <= minimum_height:
            self.face_hold_frames = 0
            return STOP, False, 'Insufficient clearance to descend - hover'
        command = (
            face_correction(face.right_cm, FACE_CENTER_TOLERANCE_CM),
            face_correction(face.distance_cm - TABLE_FACE_DISTANCE_CM, FACE_DISTANCE_TOLERANCE_CM),
            vertical,
            0,
        )
        self.face_hold_frames = self.face_hold_frames + 1 if command == STOP else 0
        return (command, self.face_hold_frames >= FACE_HOLD_FRAMES,
                f'Face {face.distance_cm:.0f}/{TABLE_FACE_DISTANCE_CM:g} cm | Height {height:.0f} cm')

    @staticmethod
    def vertical_velocity(error):
        if abs(error) <= TABLE_HEIGHT_TOLERANCE_CM:
            return 0
        speed = error * TABLE_HEIGHT_KP
        return round(max(-TABLE_VERTICAL_SPEED_LIMIT, min(TABLE_VERTICAL_SPEED_LIMIT, speed)))
