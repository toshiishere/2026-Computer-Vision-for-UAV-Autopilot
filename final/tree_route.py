"""Follow detected tape segments using the junction order in the wall-course PDF."""
from dataclasses import dataclass
from itertools import combinations, permutations
from math import atan2, cos, degrees, radians, sin

import cv2
import numpy as np

from .aruco_alignment import STOP
from .config import (
    BLACK_THRESHOLD, DIAGONAL_AXIS_MARGIN_DEG, DIAGONAL_LINE_TOLERANCE_DEG, FRAME_TIMEOUT,
    GAUSSIAN_BLUR_SIZE, HORIZONTAL_LINE_TOLERANCE_DEG, MIN_LINE_WIDTH,
    MOVE_SPEED, VERTICAL_LINE_TOLERANCE_DEG,
)


@dataclass(frozen=True)
class Leg:
    heading: int  # Image coordinates: right 0, down 90, left 180, up 270.
    end: str


@dataclass(frozen=True)
class Route:
    legs: tuple[Leg, ...]


TREE_ROUTES = {
    'ginger': Route((
        Leg(270, 'Entry elbow'),
        Leg(180, 'Right base'),
        Leg(236, 'Right inner corner'),
        Leg(0, 'Right outer corner'),
        Leg(222, 'Apex'),
        Leg(90, 'Trunk base'),
        Leg(180, 'Exit marker'),
    )),
    'snorlax': Route((
        Leg(270, 'Entry elbow'),
        Leg(180, 'Trunk base'),
        Leg(270, 'Apex'),
        Leg(135, 'Left outer corner'),
        Leg(0, 'Left inner corner'),
        Leg(129, 'Left base'),
        Leg(180, 'Exit marker'),
    )),
}

JUNCTION_CONFIRM_RADIUS_PX = 150
JUNCTION_CONFIRM_FRAMES = 3
LINE_TRACK_RADIUS_PX = 150
RAY_ANGLES = np.arange(0, 360, 3)
RAY_VECTORS = np.column_stack((np.cos(np.deg2rad(RAY_ANGLES)), np.sin(np.deg2rad(RAY_ANGLES))))
RAY_OFFSETS = np.arange(18, 40, 7)[:, None, None] * RAY_VECTORS

# Headings of all branches pointing out from each junction in the PDF.
JUNCTION_SIGNATURES = {
    'J0': ('Entry elbow', (90, 180)),
    'J1': ('Right base', (0, 180, 236)),
    'J2': ('Right inner corner', (0, 56)),
    'J3': ('Right outer corner', (180, 222)),
    'J4': ('Apex', (42, 90, 135)),
    'J5': ('Trunk base', (0, 180, 270)),
    'J6': ('Left outer corner', (0, 315)),
    'J7': ('Left inner corner', (129, 180)),
    'J8': ('Left base', (0, 180, 309)),
}
JUNCTION_IDS_BY_NAME = {name: junction_id for junction_id, (name, _) in JUNCTION_SIGNATURES.items()}


def heading_vector(angle):
    theta = radians(angle)
    return np.array((cos(theta), sin(theta)))


def angle_distance(measured, expected):
    return abs((measured - expected + 180) % 360 - 180)


def matches_heading(measured, expected):
    error = angle_distance(measured, expected)
    if expected % 180 == 0:
        return error <= HORIZONTAL_LINE_TOLERANCE_DEG
    if expected % 180 == 90:
        return error <= VERTICAL_LINE_TOLERANCE_DEG
    axis_error = abs((measured + 45) % 90 - 45)
    return axis_error >= DIAGONAL_AXIS_MARGIN_DEG and error <= DIAGONAL_LINE_TOLERANCE_DEG


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


@dataclass(frozen=True)
class Segment:
    start: np.ndarray
    direction: np.ndarray
    length: float

    @property
    def end(self):
        return self.start + self.length * self.direction

    def nearest(self, point):
        along = np.clip(np.dot(point - self.start, self.direction), 0, self.length)
        return self.start + along * self.direction


def segment_intersection(first, second):
    """Intersect finite Hough segments with a small margin for broken edges."""
    divisor = cross(first.direction, second.direction)
    if abs(divisor) < 0.3:
        return None
    delta = second.start - first.start
    a = cross(delta, second.direction) / divisor
    b = cross(delta, first.direction) / divisor
    if -24 <= a <= first.length + 24 and -24 <= b <= second.length + 24:
        return first.start + a * first.direction
    return None


def segments_for_heading(segments, heading):
    direction = heading_vector(heading)
    for segment in segments:
        tangent = segment.direction
        if tangent @ direction < 0:
            segment = Segment(segment.end, -tangent, segment.length)
            tangent = segment.direction
        if not matches_heading(degrees(atan2(tangent[1], tangent[0])), heading):
            continue
        yield segment


def window_edge(segment, width, height):
    """Extend the directed segment to its first intersection with the image border."""
    end = segment.end
    distances = []
    for coordinate, component, limit in zip(end, segment.direction, (width - 1, height - 1)):
        if abs(component) > 1e-6:
            boundary = limit if component > 0 else 0
            distances.append((boundary - coordinate) / component)
    return end + max(0.0, min(distances)) * segment.direction


def junction_signature(tape, point):
    """Match the number and directions of visible arms without using the route."""
    samples = np.rint(point + RAY_OFFSETS).astype(int)
    x, y = samples[..., 0], samples[..., 1]
    height, width = tape.shape
    if x.min() < 0 or x.max() >= width or y.min() < 0 or y.max() >= height:
        return None
    support = (tape[y, x] > 0).all(axis=0)
    starts = np.flatnonzero(support & ~np.roll(support, 1))
    if len(starts) not in (2, 3):
        return None
    arms = []
    for start in starts:
        end = start
        while support[end % len(support)]:
            end += 1
        arms.append((start + (end - start - 1) / 2) * 3 % 360)

    matches = []
    for junction_id, (_, expected) in JUNCTION_SIGNATURES.items():
        if len(arms) != len(expected):
            continue
        for order in permutations(expected):
            if all(matches_heading(measured, target) for measured, target in zip(arms, order)):
                matches.append((sum(angle_distance(a, b) for a, b in zip(arms, order)), junction_id))
    return min(matches, default=None)


def tape_segments(lines):
    segments = []
    for x0, y0, x1, y1 in lines:
        start = np.array((x0, y0), dtype=float)
        delta = np.array((x1 - x0, y1 - y0), dtype=float)
        length = np.linalg.norm(delta)
        if length:
            segments.append(Segment(start, delta / length, length))
    return segments


def recognize_junctions(tape, segments, center):
    """Classify junctions across the frame independently of the current route."""
    matches = []
    visited = set()
    for first, second in combinations(segments, 2):
        point = segment_intersection(first, second)
        if point is None:
            continue
        cell = tuple(np.rint(point / 4).astype(int))
        if cell in visited:
            continue
        visited.add(cell)
        result = junction_signature(tape, point)
        if result is not None:
            error, junction_id = result
            matches.append((error, junction_id, point))
    recognized = {}
    for _, junction_id, point in sorted(matches, key=lambda match: match[0]):
        if junction_id not in recognized and all(np.linalg.norm(point - other) > 20 for other in recognized.values()):
            recognized[junction_id] = point
    return sorted(recognized.items(), key=lambda item: np.linalg.norm(item[1] - center))


class ChristmasFollower:
    def __init__(self, route):
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MIN_LINE_WIDTH, MIN_LINE_WIDTH))
        self.select_route(route)

    def select_route(self, route):
        if route not in TREE_ROUTES:
            raise ValueError(f'Unknown tree route: {route}')
        self.route = route
        self.reset()

    @property
    def plan(self):
        return TREE_ROUTES[self.route]

    @property
    def approaching_exit(self):
        return self.leg_index == len(self.plan.legs) - 1

    def reset(self):
        self.leg_index = 0
        self.last_frame = None
        self.has_line = False
        self.recognized_junctions = []
        self.clear_junction()

    def clear_junction(self):
        self.junction = None
        self.junction_frames = 0

    def follow_line(self, frame, valid_mask, gray, now):
        if self.last_frame is not None and now - self.last_frame > FRAME_TIMEOUT:
            self.clear_junction()
        self.last_frame = now
        gray = cv2.GaussianBlur(gray, (GAUSSIAN_BLUR_SIZE,) * 2, 0)
        _, tape = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        tape = cv2.morphologyEx(cv2.bitwise_and(tape, valid_mask), cv2.MORPH_OPEN, self.kernel)
        edges = cv2.Canny(tape, 50, 150)
        centerline = cv2.ximgproc.thinning(tape)
        features = cv2.bitwise_or(edges, centerline)
        detected = cv2.HoughLinesP(features, 1, np.pi / 180, 14, minLineLength=22, maxLineGap=12)
        lines = detected.reshape(-1, 4) if detected is not None else ()

        h, w = gray.shape
        center = np.array((w // 2, h // 2))
        segments = tape_segments(lines)
        self.recognized_junctions = recognize_junctions(tape, segments, center)
        junctions = dict(self.recognized_junctions)
        leg = self.plan.legs[self.leg_index]
        vertex = junctions.get(JUNCTION_IDS_BY_NAME.get(leg.end))
        source = None
        if self.leg_index:
            source = junctions.get(JUNCTION_IDS_BY_NAME[self.plan.legs[self.leg_index - 1].end])
        direction = heading_vector(leg.heading)
        candidates = list(segments_for_heading(segments, leg.heading))
        anchor = vertex if vertex is not None else source
        if anchor is None:
            anchor = center
        line = min(candidates, key=lambda segment: np.linalg.norm(segment.nearest(anchor) - anchor),
                   default=None)
        target = vertex
        if target is None and line is not None:
            edge = window_edge(line, w, h)
            if (np.linalg.norm(line.nearest(center) - center) <= LINE_TRACK_RADIUS_PX
                    and (edge - center) @ direction > 3):
                target = edge
        self.has_line = target is not None
        command = STOP
        if target is None:
            self.clear_junction()
        else:
            delta = target - center
            distance = np.linalg.norm(delta)
            following = None
            if not self.approaching_exit:
                following = junctions.get(JUNCTION_IDS_BY_NAME.get(self.plan.legs[self.leg_index + 1].end))
            # Nearby corners can share the same arrival zone. Confirm the closest route corner.
            if (vertex is not None and distance <= JUNCTION_CONFIRM_RADIUS_PX
                    and all(distance < np.linalg.norm(neighbor - center)
                            for neighbor in (source, following) if neighbor is not None)):
                if self.junction is None or np.linalg.norm(vertex - self.junction) > 20:
                    self.junction_frames = 0
                self.junction = vertex
                self.junction_frames += 1
                if self.junction_frames >= JUNCTION_CONFIRM_FRAMES:
                    self.leg_index += 1
                    self.clear_junction()
                # Brake at the corner until the new heading is selected.
            else:
                self.clear_junction()
                speed = min(MOVE_SPEED, max(5, distance * 0.3))
                lr, ud = np.rint(delta * speed / distance).astype(int)
                command = (int(lr), 0, -2 * int(ud), 0)

        frame[edges > 0] = (0, 80, 255)
        frame[centerline > 0] = (0, 200, 0)
        if line is not None:
            for segment in candidates:
                if (abs(cross(line.direction, segment.direction)) < 0.14
                        and abs(cross(line.direction, segment.start - line.start)) <= MIN_LINE_WIDTH):
                    cv2.line(frame, tuple(np.rint(segment.start).astype(int)),
                             tuple(np.rint(segment.end).astype(int)), (255, 210, 0), 3)
        if vertex is not None:
            cv2.circle(frame, tuple(np.rint(vertex).astype(int)), 10, (255, 210, 0), 2)
        for junction_id, position in self.recognized_junctions:
            point = tuple(np.rint(position).astype(int))
            cv2.circle(frame, point, 5, (255, 255, 0), -1)
            cv2.putText(frame, junction_id, (point[0] + 8, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        return command

    @staticmethod
    def draw_motion(frame, command):
        lr, _, ud, _ = command
        if lr or ud:
            height, width = frame.shape[:2]
            center = width // 2, height // 2
            tip = center[0] + 4 * lr, center[1] - 4 * ud
            cv2.arrowedLine(frame, center, tip, (255, 255, 255), 3, cv2.LINE_AA)
