"""Follow detected tape segments using the junction order in the wall-course PDF."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from math import atan2, cos, degrees, radians, sin

import cv2
import numpy as np

from .aruco_alignment import STOP
from .config import (
    BLACK_THRESHOLD, DIAGONAL_AXIS_MARGIN_DEG, DIAGONAL_LINE_TOLERANCE_DEG, FRAME_TIMEOUT,
    GAUSSIAN_BLUR_SIZE, HORIZONTAL_LINE_TOLERANCE_DEG, JUNCTION_APPROACH_KP,
    JUNCTION_REFERENCE_TAPE_WIDTH_PX, LINE_RECOVERY_SPEED, LINE_RECOVERY_TIMEOUT_SECONDS,
    LINE_VERTICAL_SPEED_SCALE, MIN_LINE_WIDTH, MOVE_SPEED, VERTICAL_LINE_TOLERANCE_DEG,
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
RAY_OFFSETS_PER_TAPE_WIDTH = np.array((1.6, 2.4, 3.2, 4.0))[:, None, None] * RAY_VECTORS
SHORT_RAY_OFFSETS = np.arange(18, 40, 7)[:, None, None] * RAY_VECTORS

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
# Neighbors in the same order as the outward headings above.
JUNCTION_NEIGHBORS = {
    'J0': ('ID 1', 'J1'),
    'J1': ('J0', 'J5', 'J2'),
    'J2': ('J3', 'J1'),
    'J3': ('J2', 'J4'),
    'J4': ('J3', 'J5', 'J6'),
    'J5': ('J1', 'J8', 'J4'),
    'J6': ('J7', 'J4'),
    'J7': ('J8', 'J6'),
    'J8': ('J5', 'ID 2', 'J7'),
}
VISIBLE_JUNCTION_COLOR = (255, 255, 0)
OFFSCREEN_JUNCTION_COLOR = (0, 165, 255)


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


def segment_intersection(first, second, margin=24):
    """Intersect finite Hough segments with a small margin for broken edges."""
    divisor = cross(first.direction, second.direction)
    if abs(divisor) < 0.3:
        return None
    delta = second.start - first.start
    a = cross(delta, second.direction) / divisor
    b = cross(delta, first.direction) / divisor
    if -margin <= a <= first.length + margin and -margin <= b <= second.length + margin:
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


def junction_signature(tape, point, ray_offsets):
    """Match the number and directions of visible arms without using the route."""
    samples = np.rint(point + ray_offsets).astype(int)
    x, y = samples[..., 0], samples[..., 1]
    height, width = tape.shape
    if x.min() < 0 or x.max() >= width or y.min() < 0 or y.max() >= height:
        return None
    support = (tape[y, x] > 0).all(axis=0)
    starts = np.flatnonzero(support & ~np.roll(support, 1))
    arms = []
    for start in starts:
        end = start
        while support[end % len(support)]:
            end += 1
        if end - start >= 2:
            arms.append((start + (end - start - 1) / 2) * 3 % 360)
    if len(arms) not in (2, 3):
        return None
    return match_junction_arms(tuple(arms))


@lru_cache(maxsize=4096)
def match_junction_arms(arms):
    """Reuse signature matches for repeated, quantized branch angles."""
    matches = []
    for junction_id, (_, expected) in JUNCTION_SIGNATURES.items():
        if len(arms) != len(expected):
            continue
        for order in permutations(expected):
            if all(matches_heading(measured, target) for measured, target in zip(arms, order)):
                matches.append((sum(angle_distance(a, b) for a, b in zip(arms, order)), junction_id))
    return min(matches, default=None)


def thin_tape(tape):
    """Thin occupied tape regions with the same one-pixel border as the full frame."""
    centerline = np.zeros_like(tape)
    x, y, width, height = cv2.boundingRect(tape)
    if not width or not height:
        return centerline

    bounds = np.s_[max(0, y - 1):y + height + 1, max(0, x - 1):x + width + 1]
    region = tape[bounds]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    component_areas = (stats[1:, cv2.CC_STAT_WIDTH] + 2) * (stats[1:, cv2.CC_STAT_HEIGHT] + 2)
    if count <= 2 or np.sum(component_areas) >= 0.75 * region.size:
        centerline[bounds] = cv2.ximgproc.thinning(region)
        return centerline

    output = centerline[bounds]
    for index, (left, top, w, h, _) in enumerate(stats[1:], start=1):
        part = np.s_[max(0, top - 1):top + h + 1, max(0, left - 1):left + w + 1]
        membership = labels[part] == index
        skeleton = cv2.ximgproc.thinning(membership.astype(np.uint8) * 255)
        output[part][membership] = skeleton[membership]
    return centerline


def mask_ceiling(tape):
    """Remove a broad, top-connected dark region above the cabinet edge."""
    height, width = tape.shape
    blocks = 24
    search_bottom = height // 3
    dark_depth = round(2 * JUNCTION_REFERENCE_TAPE_WIDTH_PX)
    light_depth = max(12, round(JUNCTION_REFERENCE_TAPE_WIDTH_PX / 2))
    if search_bottom <= dark_depth or width < blocks:
        return

    dark = cv2.resize(tape[:search_bottom + light_depth].astype(np.float32) / 255,
                      (blocks, search_bottom + light_depth), interpolation=cv2.INTER_AREA)
    sums = np.vstack((np.zeros((1, blocks)), np.cumsum(dark, axis=0)))
    rows = np.arange(dark_depth, search_bottom)
    above = (sums[rows] - sums[rows - dark_depth]) / dark_depth
    below = (sums[rows + light_depth] - sums[rows]) / light_depth

    # Tape is too narrow to fill the upper band and usually has light wall above it.
    edge_depth = 5
    contrast = (2 * sums[rows] - sums[rows - edge_depth] - sums[rows + edge_depth]) / edge_depth
    valid = ((above >= 0.75) & (below <= 0.25) & (sums[rows] / rows[:, None] >= 0.65)
             & (contrast >= 0.4))
    columns = np.flatnonzero(valid.any(axis=0))
    if columns.size < 16:
        return

    edge_rows = rows[np.argmax(np.where(valid[:, columns], contrast[:, columns], -1), axis=0)]
    x = (columns + 0.5) * width / blocks
    first, second = np.triu_indices(columns.size, 1)
    wide = x[second] - x[first] >= width / 3
    if not wide.any():
        return
    left, right = first[wide], second[wide]
    slope = float(np.median((edge_rows[right] - edge_rows[left]) / (x[right] - x[left])))
    intercept = float(np.median(edge_rows - slope * x))
    inliers = np.abs(edge_rows - (slope * x + intercept)) <= 8
    if abs(slope) > 0.12 or np.count_nonzero(inliers) < 16 or np.ptp(x[inliers]) < 0.6 * width:
        return

    # End the mask a few pixels above the estimated edge to leave the wall intact.
    left_bottom = int(intercept) - 5
    right_bottom = int(intercept + slope * (width - 1)) - 5
    polygon = np.array(((0, 0), (width - 1, 0), (width - 1, right_bottom), (0, left_bottom)), dtype=np.int32)
    cv2.fillConvexPoly(tape, polygon, 0)


def tape_segments(lines):
    segments = []
    for x0, y0, x1, y1 in lines:
        start = np.array((x0, y0), dtype=float)
        delta = np.array((x1 - x0, y1 - y0), dtype=float)
        length = np.linalg.norm(delta)
        if length:
            segments.append(Segment(start, delta / length, length))
    return segments


def merged_centerlines(segments):
    """Combine overlapping or adjacent Hough fragments of each skeleton line."""
    merged = []
    for segment in sorted(segments, key=lambda item: item.length, reverse=True):
        index = 0
        while index < len(merged):
            line = merged[index]
            if (abs(cross(line.direction, segment.direction)) > 0.14
                    or max(abs(cross(line.direction, p - line.start))
                           for p in (segment.start, segment.end)) > MIN_LINE_WIDTH):
                index += 1
                continue
            lo, hi = sorted((p - line.start) @ line.direction for p in (segment.start, segment.end))
            if hi < -24 or lo > line.length + 24:
                index += 1
                continue
            start = min(0, lo)
            segment = Segment(line.start + start * line.direction, line.direction,
                              max(line.length, hi) - start)
            merged.pop(index)
            index = 0
        merged.append(segment)
    return merged


def draw_endpoint(frame, point, label, color):
    h, w = frame.shape[:2]
    x, y = np.rint(point).astype(int)
    cv2.circle(frame, (x, y), 5, color, -1, cv2.LINE_AA)
    if label:
        (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        origin = max(2, min(x + 7, w - width - 3)), max(19, min(y - 7, h - 4))
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_tape(frame, lines, junctions, active, heading, source_id, target_id):
    h, w = frame.shape[:2]
    forward = heading_vector(heading)
    for line in merged_centerlines(lines):
        start, end = line.start, line.end
        reverse = Segment(end, -line.direction, line.length)
        border_start, border_end = window_edge(reverse, w, h), window_edge(line, w, h)
        on_route = (active is not None and abs(cross(active.direction, line.direction)) <= 0.14
                    and abs(cross(active.direction, start - active.start)) <= MIN_LINE_WIDTH)
        stops = []
        for junction_id, point in junctions.items():
            offset = point - start
            along = offset @ line.direction
            if (-18 <= along <= line.length + 18
                    and abs(cross(line.direction, offset)) <= MIN_LINE_WIDTH):
                stops.append((along, point, junction_id))
        stops.sort(key=lambda item: item[0])
        visible = stops.copy()
        for along, point, outward in ((0, border_start, -line.direction),
                                      (line.length, border_end, line.direction)):
            endpoint = start if along == 0 else end
            if any(abs(along - stop) <= 18 for stop, _, _ in visible):
                continue
            offscreen = np.linalg.norm(endpoint - point) <= MIN_LINE_WIDTH + 5
            label = None
            if offscreen:
                if visible:
                    _, _, junction_id = min(visible, key=lambda stop: abs(along - stop[0]))
                    angle = degrees(atan2(outward[1], outward[0]))
                    headings = JUNCTION_SIGNATURES[junction_id][1]
                    branch = min(range(len(headings)), key=lambda i: angle_distance(angle, headings[i]))
                    if matches_heading(angle, headings[branch]):
                        label = JUNCTION_NEIGHBORS[junction_id][branch]
                elif on_route:
                    label = target_id if outward @ forward > 0 else source_id
                draw_endpoint(frame, point, label, OFFSCREEN_JUNCTION_COLOR)
            else:
                point = endpoint
            stops.append((along, point, None))
        stops.sort(key=lambda item: item[0])
        color = (0, 230, 120) if on_route else (200, 200, 200)
        for (_, first, _), (_, second, _) in zip(stops, stops[1:]):
            cv2.line(frame, tuple(np.rint(first).astype(int)), tuple(np.rint(second).astype(int)),
                     color, 2, cv2.LINE_AA)
    for junction_id, point in junctions.items():
        draw_endpoint(frame, point, junction_id, VISIBLE_JUNCTION_COLOR)


def recognize_junctions(tape, segments, center, tape_width=JUNCTION_REFERENCE_TAPE_WIDTH_PX):
    """Classify junctions across the frame independently of the current route."""
    ray_offsets = RAY_OFFSETS_PER_TAPE_WIDTH * tape_width
    # A valid branch must follow the tape interior. Grazing an edge can create an extra arm.
    erosion_radius = max(1, round(0.16 * tape_width))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion_radius + 1,) * 2)
    tape_interior = cv2.erode(tape, kernel)
    height, width = tape.shape
    step = max(3, round(tape_width / 3))
    shifts = np.array([(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]) * step
    matches = []
    short_matches = []
    visited = set()
    checked = set()
    for first, second in combinations(segments, 2):
        point = segment_intersection(first, second, margin=max(24, 2 * tape_width))
        if point is None:
            continue
        cell = tuple(np.rint(point / step).astype(int))
        if cell in visited:
            continue
        visited.add(cell)
        # Close masks such as the entry marker can hide the far part of an arm.
        # Keep the short profile as a fallback for the original intersection.
        short_result = junction_signature(tape, point, SHORT_RAY_OFFSETS)
        if short_result is not None:
            error, junction_id = short_result
            short_matches.append((error, junction_id, point))
        for x, y in np.rint(point).astype(int) + shifts:
            cell = (x // 3, y // 3)
            if not (0 <= x < width and 0 <= y < height and tape[y, x]) or cell in checked:
                continue
            checked.add(cell)
            # Use a shorter profile at an image edge when the farthest samples are clipped.
            room = min(x, width - 1 - x, y, height - 1 - y)
            radius_in_tape_widths = min(4, room / tape_width)
            if radius_in_tape_widths < 2.6:
                continue
            candidate = np.array((x, y))
            result = junction_signature(tape_interior, candidate, ray_offsets * (radius_in_tape_widths / 4))
            if result is not None:
                error, junction_id = result
                matches.append((error, junction_id, candidate))
    recognized = {}
    ranked = sorted(matches, key=lambda match: match[0]) + sorted(short_matches, key=lambda match: match[0])
    for _, junction_id, point in ranked:
        if (junction_id not in recognized
                and all(np.linalg.norm(point - other) > 2 * tape_width for other in recognized.values())):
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
        self.travel_direction = None
        self.recovery_started = None
        self.recovery_status = ''
        self.clear_junction()

    def clear_junction(self):
        self.junction = None
        self.junction_frames = 0

    def recover_line(self, source, source_id, center, now):
        if source is not None:
            delta = source - center
            distance = np.linalg.norm(delta)
            self.recovery_started = None
            if distance > JUNCTION_CONFIRM_RADIUS_PX:
                self.recovery_status = f'Returning to {source_id}'
                return self.move_in_image(delta / distance, LINE_RECOVERY_SPEED)
            self.recovery_status = f'At {source_id} | Backing up to find next line'
            return (0, -LINE_RECOVERY_SPEED, 0, 0)
        if self.recovery_started is None:
            self.recovery_started = now
        if (source_id != 'ID 1' and self.travel_direction is not None
                and now - self.recovery_started < LINE_RECOVERY_TIMEOUT_SECONDS):
            self.recovery_status = f'Retracing toward {source_id}'
            return self.move_in_image(-self.travel_direction, LINE_RECOVERY_SPEED)
        self.recovery_status = 'Backing up to find line'
        return (0, -LINE_RECOVERY_SPEED, 0, 0)

    @staticmethod
    def move_in_image(direction, speed):
        lr, down = direction * speed
        return int(round(lr)), 0, int(round(-LINE_VERTICAL_SPEED_SCALE * down)), 0

    def follow_line(self, frame, valid_mask, gray, now):
        if self.last_frame is not None and now - self.last_frame > FRAME_TIMEOUT:
            self.clear_junction()
            self.travel_direction = None
        self.last_frame = now
        gray = cv2.GaussianBlur(gray, (GAUSSIAN_BLUR_SIZE,) * 2, 0)
        _, tape = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        mask_ceiling(tape)
        tape = cv2.morphologyEx(cv2.bitwise_and(tape, valid_mask), cv2.MORPH_OPEN, self.kernel)
        edges = cv2.Canny(tape, 50, 150)
        centerline = thin_tape(tape)
        features = cv2.bitwise_or(edges, centerline)
        detected = cv2.HoughLinesP(features, 1, np.pi / 180, 14, minLineLength=22, maxLineGap=12)
        lines = detected.reshape(-1, 4) if detected is not None else ()

        h, w = gray.shape
        center = np.array((w // 2, h // 2))
        segments = tape_segments(lines)
        tape_width = JUNCTION_REFERENCE_TAPE_WIDTH_PX
        if len(segments) >= 2:
            thickness = 2 * cv2.distanceTransform(tape, cv2.DIST_L2, cv2.DIST_MASK_3)[centerline > 0]
            if thickness.size:
                tape_width = float(np.clip(np.median(thickness), MIN_LINE_WIDTH,
                                           1.5 * JUNCTION_REFERENCE_TAPE_WIDTH_PX))
        self.recognized_junctions = recognize_junctions(tape, segments, center, tape_width)
        junctions = dict(self.recognized_junctions)
        leg = self.plan.legs[self.leg_index]
        target_id = JUNCTION_IDS_BY_NAME.get(leg.end, 'ID 2')
        source_id = 'ID 1' if self.leg_index == 0 else JUNCTION_IDS_BY_NAME[self.plan.legs[self.leg_index - 1].end]
        vertex = junctions.get(target_id)
        source = junctions.get(source_id)
        direction = heading_vector(leg.heading)
        candidates = list(segments_for_heading(segments, leg.heading))
        anchor = vertex if vertex is not None else source
        if anchor is None:
            anchor = center
        line = min(candidates, key=lambda segment: np.linalg.norm(segment.nearest(anchor) - anchor),
                   default=None)
        target = vertex
        if target is None:
            usable = []
            for candidate in candidates:
                distance = np.linalg.norm(candidate.nearest(center) - center)
                if distance > LINE_TRACK_RADIUS_PX:
                    continue
                edge = window_edge(candidate, w, h)
                if (edge - center) @ direction <= 3:
                    continue
                if source is None:
                    anchor_distance = distance
                else:
                    # A fragment can start beyond the junction while lying on the same tape.
                    anchor_distance = abs(cross(candidate.direction, source - candidate.start))
                    if anchor_distance > 2 * tape_width:
                        continue
                usable.append((anchor_distance, distance, candidate, edge))
            if usable:
                _, _, line, target = min(usable, key=lambda fit: fit[:2])
        self.has_line = target is not None
        command = STOP
        if target is None:
            self.clear_junction()
            command = self.recover_line(source, source_id, center, now)
        else:
            self.recovery_started = None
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
                    self.travel_direction = None
                    self.clear_junction()
                # Brake at the corner until the new heading is selected.
            else:
                self.clear_junction()
                speed = MOVE_SPEED
                if vertex is not None:
                    remaining = distance - JUNCTION_CONFIRM_RADIUS_PX
                    speed = min(MOVE_SPEED, max(1, JUNCTION_APPROACH_KP * remaining))
                self.travel_direction = delta / distance
                command = self.move_in_image(self.travel_direction, speed)

        overlay = cv2.HoughLinesP(centerline, 1, np.pi / 180, 14, minLineLength=22, maxLineGap=12)
        overlay_lines = tape_segments(overlay.reshape(-1, 4)) if overlay is not None else ()
        cv2.circle(frame, tuple(center), JUNCTION_CONFIRM_RADIUS_PX, (255, 180, 70), 1, cv2.LINE_AA)
        draw_tape(frame, overlay_lines, junctions, line, leg.heading, source_id, target_id)
        return command

    @staticmethod
    def draw_motion(frame, command):
        lr, _, ud, _ = command
        if lr or ud:
            height, width = frame.shape[:2]
            center = width // 2, height // 2
            tip = center[0] + 4 * lr, center[1] - 4 * ud
            cv2.arrowedLine(frame, center, tip, (255, 255, 255), 3, cv2.LINE_AA)
