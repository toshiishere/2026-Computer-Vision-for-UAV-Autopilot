"""Final mission. Press 1 to take off and start, or 2 to land.
3 starts Phase 1, 4 starts Phase 2 ArUco alignment, and 5 starts
Phase 2 line following. O forces Ginger and P forces Snorlax.
Space pauses, Enter resumes, and Q/Esc quits. W/S/A/D/Z/X/C/V move manually.
"""
import argparse
import ctypes
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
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
from final.phase_controls import PhaseControls

from final.config import (
    ARUCO_MARKER_SIZE_CM, CALIBRATION_PATH, DEFAULT_ROUTE, DOLL_WEIGHTS_PATH, DOLL_YOLOV7_PATH,
    FRAME_TIMEOUT, KEY_DISPLAY_SECONDS, LANDING_PASS_DISTANCE_CM, LANDING_PASS_SPEED_CM_S,
    LANDING_PASS_TIMEOUT_SECONDS,
    MANUAL_CONTROL_SPEED, MANUAL_TIMEOUT, RC_HOVER_VERTICAL_OFFSET,
    WALL_EXIT_POST_TURN_BACKOFF_CM, WALL_EXIT_POST_TURN_TIMEOUT_SECONDS,
    WALL_EXIT_TURN_DEGREES, WALL_EXIT_TURN_TIMEOUT_SECONDS,
)
from final.doll_vision import DollVote, YoloDollDetector
from final.recording import RunRecording
from final.tree_route import TREE_ROUTES

MANUAL_DIRECTIONS = {
    ord('w'): (0, 1, 0, 0), ord('s'): (0, -1, 0, 0),
    ord('a'): (-1, 0, 0, 0), ord('d'): (1, 0, 0, 0),
    ord('z'): (0, 0, 1.5, 0), ord('x'): (0, 0, -1.5, 0),
    ord('c'): (0, 0, 0, 1), ord('v'): (0, 0, 0, -1),
}
STAGE_SHORTCUTS = {
    ord('3'): (0, 'align_face', 'Phase 1'),
    ord('4'): (1, 'align_entry', 'Phase 2 | Align entry marker'),
    ord('5'): (1, 'follow_wall', 'Phase 2 | Follow line'),
}
ROUTE_SHORTCUTS = {ord('o'): 'ginger', ord('p'): 'snorlax'}


def manual_velocity(keys):
    directions = [MANUAL_DIRECTIONS[key] for key in keys]
    return tuple(round(max(-100, min(100, MANUAL_CONTROL_SPEED * sum(axis))))
                 for axis in zip(STOP, *directions))


def with_hover_trim(command):
    lr, fb, ud, yaw = command
    return lr, fb, max(-100, min(100, ud + RC_HOVER_VERTICAL_OFFSET)), yaw


def execute_blocking_command(drone, command, timeout):
    """Send one blocking flight command without retrying on an uncertain result."""
    response = drone.send_command_with_return(command, timeout=timeout)
    return str(response).strip().lower() == 'ok'


def run_flight_command(drone, operation, *args):
    if drone.is_flying:
        drone.send_rc_control(*STOP)
    return operation(*args) is not False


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
    parser.add_argument('--route', choices=TREE_ROUTES,
                        help='Force the Phase 2 route for practice. Phase 4 starts a fresh vote.')
    parser.add_argument('--doll-weights', type=Path, default=DOLL_WEIGHTS_PATH)
    parser.add_argument('--yolov7-dir', type=Path, default=DOLL_YOLOV7_PATH)
    args = parser.parse_args()
    if not isfinite(args.marker_size) or args.marker_size <= 0:
        parser.error('--marker-size must be positive and finite')
    intrinsic, distortion = load_calibration(args.calibration)

    from djitellopy import Tello

    aruco_vision = ArucoVision(intrinsic, distortion, args.marker_size)
    face_distance = FaceDistance(intrinsic, distortion)
    try:
        doll_detector = YoloDollDetector(args.doll_weights, args.yolov7_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        if args.route is None:
            parser.error(f'Doll recognition could not start: {error}. Use --route for practice.')
        print(f'YOLO unavailable: {error}. Use O/P in Phase 4 to select a landing side.', file=sys.stderr)
        doll_detector = None
    doll_vote = DollVote(doll_detector)
    landing_vote = DollVote(doll_detector, executor=doll_vote.executor)
    if args.route is not None:
        doll_vote.force_route(args.route)
    face_phase = Phase1(face_distance, aruco_vision, doll_vote)
    wall_phase = Phase2(aruco_vision, args.route or DEFAULT_ROUTE)
    table_phase = Phase3(aruco_vision)
    landing_phase = Phase4(aruco_vision, doll_vote=landing_vote)
    height_phases = (face_phase, table_phase, landing_phase)
    phases = (face_phase, wall_phase, table_phase, landing_phase)
    phase_index = 0

    def mission_rc(command):
        phase = phases[phase_index]
        if phase is landing_phase or (phase is table_phase and mission_active and phase.step != 'reach_backoff_height'):
            return command
        if mission_active and phase is face_phase and phase.recovering_entry and command != STOP:
            return command
        return with_hover_trim(command)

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
    controls = PhaseControls()
    recording = RunRecording()
    last_key_label = ''
    key_label_until = 0.0
    waiting_frame = np.zeros((720, 960, 3), np.uint8)
    drone = Tello()
    flight_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='tello-flight')
    pending_flight = None
    pending_action = None
    land_requested = False
    quit_requested = False
    shutdown_landing_finished = False

    def begin_flight(action, label, operation, *args):
        nonlocal pending_flight, pending_action, command, status
        pending_action = action
        command = STOP
        status = label
        pending_flight = flight_executor.submit(run_flight_command, drone, operation, *args)

    rc_filter = RCLogFilter()
    drone.LOGGER.addFilter(rc_filter)
    try:
        drone.connect()
        print(__doc__)
        print(f'Battery: {drone.get_battery()}%')
        drone.streamon()
        reader = drone.get_frame_read()
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, controls.on_mouse)
        cv2.imshow(window, controls.draw(waiting_frame, phase_index, face_phase.step))
        recording.write(waiting_frame, monotonic())
        while True:
            key = cv2.waitKey(20)
            key = key & 0xff if key >= 0 else -1
            if ord('A') <= key <= ord('Z'):
                key += 32
            now = monotonic()
            window_closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            quit_requested = quit_requested or window_closed or key in (ord('q'), 27)
            movement_keys = keyboard.movement_keys(key, now)
            show_key_press = key in (10, 13, 27) or 32 <= key < 127
            if show_key_press:
                last_key_label = {10: 'Enter', 13: 'Enter', 27: 'Esc', 32: 'Space'}.get(key, chr(key).upper())
            if not movement_keys:
                ignore_held_movement = False
            if key == ord('2') and (drone.is_flying or pending_action == 'takeoff'):
                land_requested = True
                mission_active = False
            if pending_flight is not None and key == ord(' ') and mission_active:
                mission_active = False
                paused_since = now

            if pending_flight is not None and pending_flight.done():
                action = pending_action
                try:
                    succeeded = pending_flight.result()
                except Exception as error:
                    print(f'Tello {action} failed: {error}', file=sys.stderr)
                    succeeded = False
                pending_flight = pending_action = None
                if action == 'takeoff':
                    if succeeded:
                        phase_index = 0
                        face_phase.reset()
                        table_phase.reset()
                        status = 'Started Phase 1' if mission_active else 'Takeoff complete | Paused'
                    else:
                        mission_active = False
                        status = 'Takeoff not confirmed'
                elif action in ('land', 'mission_land'):
                    mission_active = False
                    land_requested = False
                    shutdown_landing_finished = quit_requested
                    status = 'Landed' if succeeded else 'Landing not confirmed'
                    if succeeded and action == 'mission_land':
                        status = 'Mission complete'
                elif action == 'turn':
                    table_phase.finish_turn(succeeded)
                    status = 'Right turn complete' if succeeded else 'Right turn not confirmed | Hover'
                elif action == 'reverse':
                    table_phase.finish_reverse(succeeded)
                    status = 'Post-turn reverse complete' if succeeded else 'Post-turn reverse not confirmed | Hover'
                elif action == 'pass':
                    landing_phase.finish_pass(succeeded)
                    status = 'Pass complete | Climbing' if succeeded else 'Under-board move not confirmed | Hover'

            if pending_flight is None and (land_requested or quit_requested):
                if drone.is_flying and not shutdown_landing_finished:
                    mission_active = False
                    begin_flight('land', 'Landing', drone.land)
                else:
                    land_requested = False
            inputs_blocked = pending_flight is not None or quit_requested or land_requested
            if not inputs_blocked and key in ROUTE_SHORTCUTS:
                route = ROUTE_SHORTCUTS[key]
                if phases[phase_index] is landing_phase:
                    landing_vote.force_route(route)
                    landing_phase.select_route(route)
                    command = STOP
                else:
                    doll_vote.force_route(route)
                    wall_phase.select_route(route)
                if phases[phase_index] is wall_phase:
                    command = STOP
            selection = controls.take_selection()
            if inputs_blocked:
                keyboard.recent.clear()
                ignore_held_movement = bool(movement_keys)
            elif selection is not None:
                if not drone.is_flying:
                    status = 'Press 1 to take off before selecting a phase or stage'
                else:
                    index, stage, label = selection
                    phase = phases[index]
                    phase_index = index
                    if mission_active:
                        paused_since = now
                    mission_active = False
                    keyboard.recent.clear()
                    ignore_held_movement = bool(movement_keys)
                    command = STOP
                    drone.send_rc_control(*mission_rc(STOP))
                    if phase is wall_phase:
                        wall_phase.select_route(doll_vote.route or DEFAULT_ROUTE)
                    if stage is None:
                        phase.reset()
                    else:
                        phase.reset(stage)
                    paused_since = None
                    status = f'Selected {label} | Enter to start'
            elif key in STAGE_SHORTCUTS or key == ord(' ') or (key == ord('1') and not drone.is_flying):
                if mission_active:
                    paused_since = now
                mission_active = False
                command = STOP
                keyboard.recent.clear()
                ignore_held_movement = bool(movement_keys)
                status = 'Paused'
                if drone.is_flying:
                    drone.send_rc_control(*mission_rc(STOP))
                if key == ord('1'):
                    mission_active = True
                    paused_since = None
                    begin_flight('takeoff', 'Taking off', drone.takeoff)
                elif key in STAGE_SHORTCUTS:
                    if drone.is_flying:
                        phase_index, stage, label = STAGE_SHORTCUTS[key]
                        phase = phases[phase_index]
                        if phase is wall_phase:
                            wall_phase.select_route(doll_vote.route or DEFAULT_ROUTE)
                        phase.reset(stage)
                        mission_active = True
                        paused_since = None
                        status = f'Started {label}'
                    else:
                        status = 'Press 1 to take off before using stage shortcuts'
            elif key in (10, 13, ord('1')) and drone.is_flying and not mission_active:
                keyboard.recent.clear()
                ignore_held_movement = bool(movement_keys)
                if phases[phase_index] in height_phases:
                    phases[phase_index].resume(now, paused_since)
                elif phases[phase_index] is wall_phase:
                    wall_phase.reset_alignment()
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
            source = reader.frame
            new_frame = source is not None and source.size > 0 and source is not previous_frame
            if new_frame:
                frame_gap = now - last_frame_time
                frame_gap_ms = frame_gap * 1000
                previous_frame, last_frame_time = source, now
                frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
                if pending_action == 'pass' and landing_phase.route is None:
                    landing_vote.update(frame, None, now, full_frame=True)
                if mission_active and drone.is_flying and pending_flight is None and not quit_requested:
                    phase = phases[phase_index]
                    if frame_gap > FRAME_TIMEOUT:
                        if phase in height_phases:
                            phase.reset_tracking()
                        elif phase is wall_phase:
                            wall_phase.reset_alignment()
                    if phase in height_phases:
                        command, phase_complete, status = phase.update(frame, now, drone.get_current_state())
                    else:
                        command, phase_complete, status = phase.update(frame, now)
                    decision_time = monotonic()
                    if decision_time - now <= FRAME_TIMEOUT:
                        if phase is table_phase and table_phase.telemetry_fresh(decision_time):
                            if table_phase.turn_ready:
                                begin_flight('turn', 'Turning right', execute_blocking_command, drone,
                                             f'cw {WALL_EXIT_TURN_DEGREES}', WALL_EXIT_TURN_TIMEOUT_SECONDS)
                            elif table_phase.reverse_ready:
                                begin_flight('reverse', 'Backing up after turn', execute_blocking_command, drone,
                                             f'back {WALL_EXIT_POST_TURN_BACKOFF_CM}', WALL_EXIT_POST_TURN_TIMEOUT_SECONDS)
                        elif phase is landing_phase and landing_phase.pass_ready and landing_phase.telemetry_fresh(decision_time):
                            begin_flight('pass', 'Moving under board', execute_blocking_command, drone,
                                         f'go {LANDING_PASS_DISTANCE_CM} 0 0 {LANDING_PASS_SPEED_CM_S}',
                                         LANDING_PASS_TIMEOUT_SECONDS)
                    if phase_complete and pending_flight is None and decision_time - now <= FRAME_TIMEOUT:
                        command = STOP
                        if phase_index + 1 < len(phases):
                            if phase is face_phase:
                                wall_phase.select_route(doll_vote.route)
                            phase_index += 1
                            phases[phase_index].reset()
                            status = f'Entering Phase {phase_index + 1}'
                            if phases[phase_index] is wall_phase:
                                status += f' | Route {wall_phase.follower.route}'
                        else:
                            mission_active = False
                            begin_flight('mission_land', 'Landing', drone.land)
                vision_ms = (monotonic() - now) * 1000

            now = monotonic()
            if not mission_active:
                command = manual_velocity(movement_keys) if not ignore_held_movement else STOP
            if pending_flight is None and now - last_frame_time > FRAME_TIMEOUT:
                command = STOP
                if phases[phase_index] is wall_phase:
                    wall_phase.reset_alignment()
                elif phases[phase_index] in height_phases:
                    phases[phase_index].reset_tracking()
            rc_command = STOP
            if drone.is_flying and pending_flight is None and not quit_requested:
                phase = phases[phase_index]
                if mission_active and phase is wall_phase:
                    command = wall_phase.check_telemetry(drone.get_current_state(), now, command)
                elif mission_active and phase in height_phases and not phase.telemetry_fresh(now):
                    command = STOP
                rc_command = mission_rc(command)
                drone.send_rc_control(*rc_command)
            if new_frame and (pending_action == 'reverse'
                              or (phases[phase_index] is landing_phase and rc_command[1] < 0)):
                face_distance.detect(frame)
            display = (frame if frame is not None else waiting_frame).copy()
            exiting = quit_requested and pending_flight is None
            if not exiting:
                if mission_active and phases[phase_index] is face_phase:
                    doll_vote.draw(display, now)
                elif mission_active and phases[phase_index] is landing_phase:
                    landing_vote.draw(display, now)
                if mission_active and phases[phase_index] is wall_phase and wall_phase.step == 'follow_wall':
                    wall_phase.follower.draw_motion(display, rc_command)
                hud = [f'Phase {phase_index + 1} | {status}',
                       '1: start | 2: land | 3: Phase 1 | 4: align ArUco | 5: follow line',
                       'O: Ginger | P: Snorlax | Space: pause | Enter: resume | Q: quit',
                       f'RC LR/FB/UD/YAW {rc_command}']
                if phases[phase_index] is landing_phase:
                    selected = f' | {landing_phase.route}' if landing_phase.route is not None else ''
                    hud.append(f'Landing doll vote {landing_vote.counter:+d}{selected}')
                elif doll_vote.forced_route is not None:
                    hud.append(f'Route override {doll_vote.route} ({doll_vote.counter:+d})')
                timing = f'Vision {vision_ms:.1f} ms | Frame gap {frame_gap_ms:.1f} ms'
                if mission_active and phases[phase_index] is wall_phase:
                    timing += f' | ArUco {wall_phase.aruco_ms:.1f} ms | Line {wall_phase.line_ms:.1f} ms'
                for index, line in enumerate(hud + [timing]):
                    cv2.putText(display, line, (10, 25 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 2)
            if show_key_press:
                key_label_until = now + KEY_DISPLAY_SECONDS
            draw_key_overlay(display, movement_keys, last_key_label if now < key_label_until else '')
            recording.write(display, monotonic(), last=exiting)
            if exiting:
                break
            phase = phases[phase_index]
            active_stage = getattr(phase, 'step', 'align_landing')
            if not window_closed:
                cv2.imshow(window, controls.draw(display, phase_index, active_stage))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            flight_executor.shutdown(wait=True)
            recording.close()
            if drone.is_flying:
                try:
                    drone.send_rc_control(*mission_rc(STOP))
                finally:
                    drone.land()
        finally:
            try:
                drone.end()
            finally:
                cv2.destroyAllWindows()
                drone.LOGGER.removeFilter(rc_filter)
                doll_vote.close()


if __name__ == '__main__':
    main()
