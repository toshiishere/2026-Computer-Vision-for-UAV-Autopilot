"""Final mission. Press 1 to take off and hover, Enter to start or resume,
T/F for Phase 2 alignment, or 4 then Enter to practice Phase 4 while airborne.
Space/3 hovers, 2 lands,
and Q/Esc quits. W/S/A/D/Z/X/C/V provide manual controls.
"""
import argparse
import ctypes
import logging
import sys
from ctypes import wintypes
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from final.aruco_alignment import ArucoVision, STOP, load_calibration
from final.cas import FaceDistance
from final.phase1 import Phase1
from final.phase2 import Phase2
from final.phase3 import Phase3
from final.phase4 import Phase4

from final.config import (
    ARUCO_MARKER_SIZE_CM, CALIBRATION_PATH, DEFAULT_ROUTE, FRAME_TIMEOUT, KEY_DISPLAY_SECONDS,
    MANUAL_CONTROL_SPEED, MANUAL_TIMEOUT, RECORD_DIRECTORY, RECORD_FPS, ROUTE_ORIENTATION,
)

MANUAL_DIRECTIONS = {
    ord('w'): (0, 1, 0, 0), ord('s'): (0, -1, 0, 0),
    ord('a'): (-1, 0, 0, 0), ord('d'): (1, 0, 0, 0),
    ord('z'): (0, 0, 1.5, 0), ord('x'): (0, 0, -1.5, 0),
    ord('c'): (0, 0, 0, 1), ord('v'): (0, 0, 0, -1),
}


def manual_velocity(keys):
    directions = [MANUAL_DIRECTIONS[key] for key in keys]
    return tuple(max(-100, min(100, MANUAL_CONTROL_SPEED * sum(axis)))
                 for axis in zip(STOP, *directions))


class ManualKeyboard:
    def __init__(self, window):
        self.window = window
        self.recent = {}
        self.user32 = ctypes.windll.user32 if sys.platform == 'win32' else None
        if self.user32 is not None:
            self.user32.GetForegroundWindow.restype = wintypes.HWND
            self.user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
            self.user32.FindWindowW.restype = wintypes.HWND
            self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
            self.user32.GetAsyncKeyState.restype = ctypes.c_short

    def movement_keys(self, key, now):
        if self.user32 is not None:
            window_handle = self.user32.FindWindowW(None, self.window)
            if not window_handle or self.user32.GetForegroundWindow() != window_handle:
                return set()
            return {code for code in MANUAL_DIRECTIONS
                    if self.user32.GetAsyncKeyState(code - 32) & 0x8000}

        # HighGUI reports key presses but has no portable key release event.
        if key in MANUAL_DIRECTIONS:
            self.recent[key] = now + MANUAL_TIMEOUT
        self.recent = {code: expiry for code, expiry in self.recent.items() if now < expiry}
        return set(self.recent)


class RCLogFilter(logging.Filter):
    def filter(self, record):
        return not (record.levelno == logging.INFO and
                    record.getMessage().startswith("Send command (no response expected): 'rc "))


class RunRecording:
    def __init__(self):
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        self.path = RECORD_DIRECTORY / f'final_{timestamp}.mp4'
        self.writer = None
        self.failed = False

    def write(self, frame, now, last=False):
        if self.failed:
            return
        if self.writer is None:
            self.size = (frame.shape[1], frame.shape[0])
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'),
                                              RECORD_FPS, self.size)
                if not self.writer.isOpened():
                    raise OSError('MP4 encoder could not be opened')
            except (OSError, cv2.error) as error:
                self.close()
                self.failed = True
                print(f'Recording unavailable: {error}', file=sys.stderr)
                return
            self.started = now
            self.frames_written = 0
            self.previous = None
            print(f'Recording: {self.path}')

        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        # Fill elapsed recording time with the last view when the UI stalls.
        frame_index = int((now - self.started) * RECORD_FPS)
        try:
            while self.frames_written < frame_index:
                self.writer.write(self.previous)
                self.frames_written += 1
            if last or self.frames_written == frame_index:
                self.writer.write(frame)
                self.frames_written += 1
        except cv2.error as error:
            self.close()
            self.failed = True
            print(f'Recording stopped: {error}', file=sys.stderr)
        self.previous = frame

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def draw_key_overlay(frame, movement_keys, last_key_label):
    labels = sorted(chr(key).upper() for key in movement_keys)
    if last_key_label and last_key_label not in labels:
        labels.append(last_key_label)
    if not labels:
        return
    label = 'Keys: ' + ' + '.join(labels)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(label, font, 0.6, 2)
    x = max(8, frame.shape[1] - width - 14)
    cv2.rectangle(frame, (x - 6, 8), (frame.shape[1] - 8, 20 + height + baseline), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, 15 + height), font, 0.6, (0, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=CALIBRATION_PATH)
    parser.add_argument('--marker-size', type=float, default=ARUCO_MARKER_SIZE_CM)
    parser.add_argument('--route', choices=ROUTE_ORIENTATION, default=DEFAULT_ROUTE,
                        help='Select the wall route while doll recognition is being developed.')
    args = parser.parse_args()
    if not isfinite(args.marker_size) or args.marker_size <= 0:
        parser.error('--marker-size must be positive and finite')
    intrinsic, distortion = load_calibration(args.calibration)

    from djitellopy import Tello

    aruco_vision = ArucoVision(intrinsic, distortion, args.marker_size)
    face_distance = FaceDistance(intrinsic, distortion)
    face_phase = Phase1(face_distance, aruco_vision)
    wall_phase = Phase2(aruco_vision, args.route)
    table_phase = Phase3(face_distance)
    landing_phase = Phase4(aruco_vision)
    phases = (face_phase, wall_phase, table_phase, landing_phase)
    phase_index = 0
    mission_active = False
    paused_since = None
    command = STOP
    ignore_held_movement = False
    previous_frame = frame = None
    last_frame_time = monotonic()
    status = 'Ready'
    vision_ms = frame_gap_ms = 0.0
    window = 'Final mission'
    keyboard = ManualKeyboard(window)
    recording = RunRecording()
    last_key_label = ''
    key_label_until = 0.0
    waiting_frame = np.zeros((720, 960, 3), np.uint8)
    drone = Tello()
    rc_filter = RCLogFilter()
    drone.LOGGER.addFilter(rc_filter)
    try:
        drone.connect()
        print(__doc__)
        print(f'Battery: {drone.get_battery()}%')
        drone.streamon()
        reader = drone.get_frame_read()
        cv2.namedWindow(window)
        cv2.imshow(window, waiting_frame)
        recording.write(waiting_frame, monotonic())
        while True:
            key = cv2.waitKey(20)
            key = key & 0xff if key >= 0 else -1
            if ord('A') <= key <= ord('Z'):
                key += 32
            now = monotonic()
            quit_requested = key in (ord('q'), 27)
            movement_keys = keyboard.movement_keys(key, now)
            show_key_press = key in (10, 13, 27) or 32 <= key < 127
            if show_key_press:
                last_key_label = {10: 'Enter', 13: 'Enter', 27: 'Esc', 32: 'Space'}.get(key, chr(key).upper())
            if not movement_keys:
                ignore_held_movement = False
            if key in map(ord, '1tf234 '):
                if mission_active:
                    paused_since = now
                mission_active = False
                command = STOP
                keyboard.recent.clear()
                ignore_held_movement = bool(movement_keys)
                status = 'Paused'
                if drone.is_flying:
                    drone.send_rc_control(*STOP)
                if key == ord('1'):
                    if not drone.is_flying:
                        drone.takeoff()
                        phase_index = 0
                        face_phase.reset()
                        paused_since = None
                    status = 'Paused | Position manually, then press Enter'
                elif key in (ord('t'), ord('f')) and drone.is_flying:
                    phase_index = 1
                    wall_phase.reset()
                    mission_active = True
                    paused_since = None
                elif key == ord('4') and drone.is_flying:
                    phase_index = 3
                    landing_phase.reset()
                    paused_since = None
                    status = 'Phase 4 practice | Enter to start'
                elif key == ord('2') and drone.is_flying:
                    drone.land()
                    status = 'Landed'
            elif key in (10, 13) and drone.is_flying and not mission_active:
                keyboard.recent.clear()
                ignore_held_movement = bool(movement_keys)
                if phases[phase_index] is face_phase:
                    face_phase.reset_tracking()
                    if face_phase.climb_started is not None and paused_since is not None:
                        face_phase.climb_started += now - paused_since
                elif phases[phase_index] is wall_phase:
                    wall_phase.reset_alignment()
                    wall_phase.follower.descent.reset()
                elif phases[phase_index] is table_phase:
                    table_phase.resume(now, paused_since)
                elif phases[phase_index] is landing_phase:
                    landing_phase.reset()
                mission_active = True
                paused_since = None
                status = 'Resumed'
            elif movement_keys and not ignore_held_movement:
                if mission_active:
                    paused_since = now
                mission_active = False
                status = 'Manual control'
            elif status == 'Manual control':
                status = 'Paused | Enter to resume'

            now = monotonic()
            source = None if quit_requested else reader.frame
            if source is not None and source.size and source is not previous_frame:
                frame_gap = now - last_frame_time
                frame_gap_ms = frame_gap * 1000
                previous_frame, last_frame_time = source, now
                frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
                if mission_active and drone.is_flying:
                    if frame_gap > FRAME_TIMEOUT:
                        if phases[phase_index] is face_phase:
                            face_phase.reset_tracking()
                        elif phases[phase_index] is wall_phase:
                            wall_phase.reset_alignment()
                        elif phases[phase_index] is table_phase:
                            table_phase.reset_tracking()
                        elif phases[phase_index] is landing_phase:
                            landing_phase.reset()
                    phase = phases[phase_index]
                    if phase is table_phase:
                        command, phase_complete, status = phase.update(frame, now, drone.get_current_state())
                    else:
                        command, phase_complete, status = phase.update(frame, now)
                    if phase_complete and monotonic() - now <= FRAME_TIMEOUT:
                        command = STOP
                        if phase_index + 1 < len(phases):
                            phase_index += 1
                            phases[phase_index].reset()
                            status = f'Entering Phase {phase_index + 1}'
                        else:
                            drone.send_rc_control(*STOP)
                            drone.land()
                            mission_active = False
                            status = 'Mission complete'
                vision_ms = (monotonic() - now) * 1000

            now = monotonic()
            if not mission_active:
                command = manual_velocity(movement_keys) if not ignore_held_movement else STOP
            if now - last_frame_time > FRAME_TIMEOUT:
                command = STOP
                if phases[phase_index] is wall_phase:
                    wall_phase.reset_alignment()
                elif phases[phase_index] is landing_phase:
                    landing_phase.reset()
            if drone.is_flying and not quit_requested:
                if mission_active and phases[phase_index] is wall_phase:
                    command = wall_phase.check_telemetry(drone.get_current_state(), now, command)
                elif mission_active and phases[phase_index] is table_phase and not table_phase.telemetry_fresh(now):
                    command = STOP
                drone.send_rc_control(*command)
            display = (frame if frame is not None else waiting_frame).copy()
            if not quit_requested:
                hud = [f'Phase {phase_index + 1} | {status}',
                       '1: takeoff | Enter: start/resume | T/F: Phase 2 | 4: Phase 4 | Space: pause | 2: land | Q: quit',
                       f'RC LR/FB/UD/YAW {command if drone.is_flying else STOP}']
                timing = f'Vision {vision_ms:.1f} ms | Frame gap {frame_gap_ms:.1f} ms'
                if mission_active and phases[phase_index] is wall_phase:
                    timing += f' | ArUco {wall_phase.aruco_ms:.1f} ms | Line {wall_phase.line_ms:.1f} ms'
                for index, line in enumerate(hud + [timing]):
                    cv2.putText(display, line, (10, 25 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 2)
            if show_key_press:
                key_label_until = now + KEY_DISPLAY_SECONDS
            draw_key_overlay(display, movement_keys, last_key_label if now < key_label_until else '')
            recording.write(display, monotonic(), last=quit_requested)
            if quit_requested or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            cv2.imshow(window, display)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            recording.close()
            if drone.is_flying:
                try:
                    drone.send_rc_control(*STOP)
                finally:
                    drone.land()
        finally:
            try:
                drone.end()
            finally:
                cv2.destroyAllWindows()
                drone.LOGGER.removeFilter(rc_filter)


if __name__ == '__main__':
    main()
