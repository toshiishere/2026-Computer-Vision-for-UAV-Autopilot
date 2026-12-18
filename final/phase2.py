"""Phase 2: align at the wall, acquire the line, follow it, and align at the exit."""
from collections import deque
import math
from math import isfinite
from time import monotonic

import cv2
import numpy as np

from .aruco_alignment import AlignController, STOP, align_marker

from .config import (
    ANGLE_TOLERANCE, ARUCO_ALIGN_HOLD_FRAMES, BLACK_THRESHOLD, CLUSTER_GAP, DEBUG_PREPROCESSING,
    DEFAULT_ROUTE, DESCENT_SECONDS, DETECTION_RANGE, GAUSSIAN_BLUR_SIZE, HORIZONTAL_OVERLAY_SIZE,
    HORIZONTAL_TOLERANCE, INITIAL_ANGLE, LINE_SEARCH_UP_SPEED, MIN_CLUSTER_POINTS, MIN_FLIGHT_TOF,
    MIN_LINE_WIDTH, MOVE_SPEED, RADIUS, REVERSE_BLOCK_SECONDS, REVERSE_TOLERANCE,
    ROUTE_ORIENTATION, TOF_DROP_STEP, TOF_MAX_GAP, TOF_MAX_PLATEAU, TOF_MAX_VALID,
    TOF_MIN_TOTAL_DROP, TOF_MIN_VALID, TOF_RISE_TOLERANCE, WALL_ENTRY_MARKER_ID,
    WALL_EXIT_MARKER_ID,
)

HORIZONTAL_OVERLAY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HORIZONTAL_OVERLAY_SIZE,) * 2)


class DescentDetector:
    """Recognize a continuous, measured descent, not just a negative RC command."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.started = None
        self.start_height = None
        self.low = None
        self.last_drop = None
        self.last_sample = None
        self.packet = None
        self.tof = None
        self.elapsed = 0.0

    def update(self, packet, now, descending):
        # DJITelloPy replaces the state dict for every received UDP packet.
        # Do not count the same cached packet as a new altitude measurement.
        if not descending:
            self.reset()
            return False
        if packet is self.packet:
            if self.last_sample is not None and now - self.last_sample > TOF_MAX_GAP:
                self.reset()
                self.packet = packet
            return False
        self.packet = packet
        try:
            height = float(packet['tof'])
        except (KeyError, TypeError, ValueError):
            self.reset()
            return False
        if not isfinite(height) or not (TOF_MIN_VALID <= height <= TOF_MAX_VALID):
            self.reset()
            return False
        self.tof = height
        restart = (self.started is None or now - self.last_sample > TOF_MAX_GAP
                   or height > self.low + TOF_RISE_TOLERANCE
                   or now - self.last_drop > TOF_MAX_PLATEAU)
        if restart:
            self.started = self.last_drop = now
            self.start_height = self.low = height
        elif height <= self.low - TOF_DROP_STEP:
            self.low = height
            self.last_drop = now
        self.last_sample = now
        self.elapsed = now - self.started
        return (self.elapsed >= DESCENT_SECONDS
                and self.start_height - height >= TOF_MIN_TOTAL_DROP)


def angle_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def classify_route_edges(edges, blurred, route):
    """Return (preferred, horizontal) Canny edge masks before circle sampling.

    Image coordinates: +x right, +y down. Sobel gives the edge normal;
    adding 90 degrees yields the tangent, treated modulo 180 degrees.
    Snorlax: '/' (135 deg); Ginger: '\\' (45 deg).
    Keep the route's orientation band, then give vertical/diagonal tangents
    priority over horizontal tangents. This classifies the line itself, not
    the direction from the image center to the circle intersection.
    """
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    if route not in ROUTE_ORIENTATION:
        raise ValueError(f'Unknown route: {route}')
    # Only Canny pixels can survive the final AND. Avoid expensive angle and
    # modulo operations on hundreds of thousands of background pixels.
    ys, xs = np.nonzero(edges)
    edge_gx, edge_gy = gx[ys, xs], gy[ys, xs]
    tangent = (np.degrees(np.arctan2(edge_gy, edge_gx)) + 90) % 180
    expected = ROUTE_ORIENTATION[route]
    error = np.abs((tangent - expected + 90) % 180 - 90)
    allowed = (error <= 45 + ANGLE_TOLERANCE) & ((edge_gx != 0) | (edge_gy != 0))
    horizontal = np.minimum(tangent, 180 - tangent) <= HORIZONTAL_TOLERANCE
    preferred_edges = np.zeros_like(edges)
    horizontal_edges = np.zeros_like(edges)
    preferred = allowed & ~horizontal
    fallback = allowed & horizontal
    preferred_edges[ys[preferred], xs[preferred]] = edges[ys[preferred], xs[preferred]]
    horizontal_edges[ys[fallback], xs[fallback]] = edges[ys[fallback], xs[fallback]]
    return preferred_edges, horizontal_edges


def circle_candidates(intersections, center, reference):
    """Group circle intersections into flight directions in image degrees."""
    ys, xs = np.where(intersections > 0)
    angles = np.degrees(np.arctan2(ys - center[1], xs - center[0])) % 360
    relative = np.sort((angles - reference + 180) % 360 - 180)
    clusters = np.split(relative, np.where(np.diff(relative) > CLUSTER_GAP)[0] + 1)
    return [(reference + float(np.mean(c))) % 360
            for c in clusters if len(c) >= MIN_CLUSTER_POINTS]


class ChristmasFollower:
    def __init__(self, route=DEFAULT_ROUTE):
        if route not in ROUTE_ORIENTATION:
            raise ValueError('DEFAULT_ROUTE must be "snorlax" or "ginger"')
        self.route = route
        self.descent = DescentDetector()
        self.reset()

    def reset(self):
        self.stage = 1
        self.history_angle = INITIAL_ANGLE
        self.recent_directions = deque()
        self.descent.reset()
        self.status = 'Stage 1 - ready'

    def follow_line(self, frame, show=True, valid_mask=None, gray=None, now=None):
        """Return RC values; draw diagnostics on frame when show is true.

        valid_mask is 255 where lines are allowed, 0 around ArUco markers/tape.
        gray may supply the original grayscale image shared with marker vision.
        The caller owns the display window. Vision runs before drawing overlays.
        """
        h, w = frame.shape[:2]
        now = monotonic() if now is None else now
        while self.recent_directions and now - self.recent_directions[0][0] >= REVERSE_BLOCK_SECONDS:
            self.recent_directions.popleft()

        def permitted(candidates):
            return [angle for angle in candidates
                    if not any(angle_distance(angle, (previous + 180) % 360) <= REVERSE_TOLERANCE
                               for _, previous in self.recent_directions)]

        center = (w // 2, h // 2)
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (GAUSSIAN_BLUR_SIZE,) * 2, 0)

        # Extract dark lines as white foreground pixels.
        _, binary = cv2.threshold(
            gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        if valid_mask is not None:
            binary = cv2.bitwise_and(binary, valid_mask)

        # Remove thin foreground lines before Canny loses width information.
        thickness_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (MIN_LINE_WIDTH, MIN_LINE_WIDTH))
        filtered = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, thickness_kernel)

        # Use the same filtered image for Canny and Sobel orientation.
        blurred = cv2.GaussianBlur(filtered, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        if valid_mask is not None:
            edges = cv2.bitwise_and(edges, valid_mask)

        if DEBUG_PREPROCESSING and show:
            cv2.imshow("1. Binary", binary)
            cv2.imshow("2. Thickness Filter", filtered)
            cv2.imshow("3. Canny", edges)

        if self.stage == 1:
            # Canny -> local line classification -> separate circle ANDs.
            preferred_edges, horizontal_edges = classify_route_edges(edges, blurred, self.route)
            reference = self.history_angle
        else:
            # Fixed left-facing 270-degree arc: 45..315, centered on 180.
            # Neither the detection mask nor selection uses history in stage 2.
            reference = 180.0

        mask = np.zeros_like(edges)
        cv2.ellipse(mask, center, (RADIUS, RADIUS), reference,
                    -DETECTION_RANGE / 2, DETECTION_RANGE / 2, 255, 3)
        if valid_mask is not None:
            mask = cv2.bitwise_and(mask, valid_mask)
        kernel = np.ones((3, 3), np.uint8)
        horizontal_intersections = np.zeros_like(edges)
        priority_text = ''
        if self.stage == 1:
            preferred_intersections = cv2.bitwise_and(
                cv2.dilate(preferred_edges, kernel, iterations=1), mask)
            horizontal_intersections = cv2.bitwise_and(
                cv2.dilate(horizontal_edges, kernel, iterations=1), mask)
            candidates = permitted(circle_candidates(preferred_intersections, center, reference))
            if candidates:
                priority_text = ' | Vertical/diagonal priority'
            else:
                candidates = permitted(circle_candidates(horizontal_intersections, center, reference))
                priority_text = ' | Horizontal fallback' if candidates else ' | No line'
            intersections = preferred_intersections
        else:
            edges = cv2.dilate(edges, kernel, iterations=1)
            intersections = cv2.bitwise_and(edges, mask)
            candidates = permitted(circle_candidates(intersections, center, reference))
        selected = None
        if candidates:
            if self.stage == 1:
                # At the bottom junction, take the upward branch instead of
                # continuing straight left. Snorlax uses the trunk; ginger the
                # upper-left diagonal. Otherwise keep the original history rule.
                upward = [a for a in candidates if 205 <= a <= 285]
                if angle_distance(reference, 180) <= 35 and upward:
                    preferred = 270 if self.route == 'snorlax' else 225
                    selected = min(upward, key=lambda a: angle_distance(a, preferred))
                else:
                    selected = min(candidates, key=lambda a: (
                        angle_distance(a, reference), angle_distance(a, 180)))
                self.history_angle = selected
            else:
                # At the bottom, prefer the left exit. On a vertical trunk,
                # prefer down over up so that we do not reverse the descent.
                # This ranking is fixed and never uses history_angle.
                def stage2_rank(angle):
                    left = angle_distance(angle, 180) <= 45
                    down = 45 <= angle <= 135
                    return (0 if left else 1 if down else 2,
                            angle_distance(angle, 180))
                selected = min(candidates, key=stage2_rank)

        command = STOP
        if selected is not None:
            self.recent_directions.append((now, selected))
            rad = math.radians(selected)
            lr = int(MOVE_SPEED * math.cos(rad))
            ud = int(-MOVE_SPEED * math.sin(rad))
            command = (lr, 0, 2 * ud, 0)  # Preserve original vertical gain.

        if show:
            output = frame
            # Show the whole detected dark-line mask, including portions away
            # from the sampling circle. Draw only after all vision calculations.
            output[filtered > 0] = (0, 0, 255)
            if self.stage == 1:
                # Color the tape near horizontal edges across the whole view.
                orange = cv2.bitwise_and(cv2.dilate(horizontal_edges, HORIZONTAL_OVERLAY_KERNEL),
                                         filtered)
                output[orange > 0] = (0, 165, 255)
            cv2.ellipse(output, center, (RADIUS, RADIUS), reference,
                        -DETECTION_RANGE / 2, DETECTION_RANGE / 2, (255, 0, 0), 2)
            output[horizontal_intersections > 0] = (0, 165, 255)
            output[intersections > 0] = (0, 0, 255)
            for angle in candidates:
                rad = math.radians(angle)
                point = (int(center[0] + RADIUS * math.cos(rad)),
                         int(center[1] + RADIUS * math.sin(rad)))
                cv2.circle(output, point, 6, (0, 255, 255), -1)
                cv2.line(output, center, point, (0, 255, 255), 1)
            if selected is not None:
                rad = math.radians(selected)
                target = (int(center[0] + RADIUS * math.cos(rad)),
                          int(center[1] + RADIUS * math.sin(rad)))
                cv2.arrowedLine(output, center, target, (0, 255, 0), 3)
            cv2.circle(output, center, 5, (0, 255, 0), -1)
            angle_text = 'NONE - HOVER' if selected is None else f'{selected:.1f} deg'
            for i, text in enumerate((f'{self.route} | Stage {self.stage}{priority_text}',
                                      f'Angle: {angle_text} | Candidates: {len(candidates)}',
                                      self.status)):
                cv2.putText(output, text, (10, 175 + 25 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return command

    def update_tof(self, packet, now, command):
        """Call each control-loop iteration, after manual/frame safety checks."""
        try:
            tof = float(packet['tof'])
        except (KeyError, TypeError, ValueError):
            tof = float('nan')
        if self.stage == 1 and self.descent.update(packet, now, command[2] < 0):
            self.stage = 2
            print('Stage 1 -> Stage 2: continuous ToF descent confirmed')
            self.status = f'Stage 2 | ToF {tof:.1f} cm'
            return True
        self.status = (f'ToF {tof:.1f} cm | Descent {self.descent.elapsed:.1f}/{DESCENT_SECONDS:g}s'
                       if self.stage == 1 else f'Stage 2 | ToF {tof:.1f} cm')
        return False


class Phase2:
    def __init__(self, aruco_vision, route):
        self.aruco_vision = aruco_vision
        self.follower = ChristmasFollower(route)
        self.alignment = AlignController()
        self.reset()

    def select_route(self, route):
        if route not in ROUTE_ORIENTATION:
            raise ValueError(f'Unknown route: {route}')
        if self.follower.route != route:
            self.follower.route = route
            self.follower.history_angle = INITIAL_ANGLE
            self.follower.recent_directions.clear()

    def reset(self, stage='align_entry'):
        self.step = 'follow_wall' if stage == 'follow_wall_2' else stage
        self.aligned_frames = 0
        self.alignment.reset()
        self.follower.reset()
        if stage == 'follow_wall_2':
            self.follower.stage = 2
            self.follower.status = 'Stage 2 - ready'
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
        if detection[0] is not None and self.step == 'follow_wall':
            self.step = 'align_exit'
            self.alignment.reset()

        if self.step in ('seek_line', 'follow_wall'):
            started = monotonic()
            mask = self.aruco_vision.line_mask(frame.shape, now)
            command = self.follower.follow_line(frame, valid_mask=mask, gray=gray, now=now)
            self.aruco_vision.draw_exclusions(frame)
            self.line_ms = (monotonic() - started) * 1000
            if self.step == 'seek_line':
                if command != STOP:
                    self.step = 'follow_wall'
                else:
                    return (0, 0, LINE_SEARCH_UP_SPEED, 0), False, 'Climbing to find the wall line'
            return command, False, f'Following {self.follower.route} | Stage {self.follower.stage}'

        command, aligned, status = align_marker(
            frame, marker_id, detection, self.aruco_vision, self.alignment)
        self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= ARUCO_ALIGN_HOLD_FRAMES:
            self.reset_alignment()
            if self.step == 'align_exit':
                return STOP, True, f'Aligned with exit marker {marker_id}'
            self.step = 'seek_line'
            return STOP, False, f'Aligned with entry marker {marker_id}'
        return command, False, status

    def reset_alignment(self):
        self.aligned_frames = 0
        self.alignment.reset()

    def check_telemetry(self, packet, now, command):
        if self.step != 'follow_wall':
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
                command = STOP
        return STOP if self.follower.update_tof(packet, now, command) else command
