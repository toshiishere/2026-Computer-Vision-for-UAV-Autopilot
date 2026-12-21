"""Watch the Phase 2 controller fly a camera window over the course PDF."""
import argparse
from math import exp
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .aruco_alignment import STOP
from .tree_route import ChristmasFollower, JUNCTION_CONFIRM_RADIUS_PX, TREE_ROUTES


COURSE_IMAGE = Path(__file__).with_name('phase2_course.png')
# Coordinates of the header, illustrations, and marker labels on the PDF raster.
COURSE_EXCLUSIONS = {
    'phase2_course.png': (
        (0, 0, 1079, 119), (330, 171, 397, 242), (676, 169, 742, 241),
        (185, 400, 229, 444), (800, 471, 1024, 607),
    ),
}
CAMERA_WIDTH, CAMERA_HEIGHT = 960, 720
ZOOM_LEVELS = (0.95, 1.0, 1.15, 1.25, 1.5, 1.75, 2, 3, 4)
ENTRY = (912, 550)
EXIT = (208, 422)
# ENTRY = (1571, 440)
# EXIT = (90, 337)
EXIT_RADIUS = 58
STEP_SECONDS = 0.08
PIXELS_PER_SECOND_PER_RC = np.array((4.0, -2.0))
VELOCITY_RESPONSE_SECONDS = 2.0
STOP_SPEED_PX_PER_SECOND = 1.0
WINDOW = 'Phase 2 simulator'


class Phase2Simulator:
    def __init__(self, course, route, *, exclusions=()):
        self.course = course
        self.zoom_index = ZOOM_LEVELS.index(1.0)
        self.pad_x = round(CAMERA_WIDTH / (2 * ZOOM_LEVELS[0]))
        self.pad_y = round(CAMERA_HEIGHT / (2 * ZOOM_LEVELS[0]))
        pad_x, pad_y = self.pad_x, self.pad_y
        self.padded = cv2.copyMakeBorder(course, pad_y, pad_y, pad_x, pad_x,
                                         cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mask = np.full(course.shape[:2], 255, dtype=np.uint8)
        for left, top, right, bottom in exclusions:
            cv2.rectangle(mask, (left, top), (right, bottom), 0, -1)
        self.padded_mask = cv2.copyMakeBorder(mask, pad_y, pad_y, pad_x, pad_x,
                                              cv2.BORDER_CONSTANT, value=0)
        self.follower = ChristmasFollower(route)
        self.reset(route)

    def reset(self, route):
        self.follower.select_route(route)
        self.position = np.array(ENTRY, dtype=float)
        self.velocity = np.zeros(2)
        self.camera_position = ENTRY
        self.path = [ENTRY]
        self.sim_time = 0.0
        self.command = STOP
        self.braking = False
        self.finished = False
        self.refresh_preview()

    def refresh_preview(self):
        self.camera, _ = self.camera_frame()
        cv2.circle(self.camera, (CAMERA_WIDTH // 2, CAMERA_HEIGHT // 2),
                   JUNCTION_CONFIRM_RADIUS_PX, (255, 180, 70), 1, cv2.LINE_AA)

    @property
    def zoom(self):
        return ZOOM_LEVELS[self.zoom_index]

    @property
    def view_half_size(self):
        return round(CAMERA_WIDTH / (2 * self.zoom)), round(CAMERA_HEIGHT / (2 * self.zoom))

    def change_zoom(self, step):
        index = max(0, min(len(ZOOM_LEVELS) - 1, self.zoom_index + step))
        if index != self.zoom_index:
            self.zoom_index = index
            self.refresh_preview()

    def camera_frame(self):
        x, y = self.camera_position
        x, y = x + self.pad_x, y + self.pad_y
        half_width, half_height = self.view_half_size
        bounds = np.s_[y - half_height:y + half_height, x - half_width:x + half_width]
        size = (CAMERA_WIDTH, CAMERA_HEIGHT)
        frame = cv2.resize(self.padded[bounds], size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(self.padded_mask[bounds], size, interpolation=cv2.INTER_NEAREST)
        return frame, mask

    def tick(self):
        if self.finished:
            return
        self.advance_motion()
        self.sim_time += STEP_SECONDS
        self.camera_position = tuple(np.rint(self.position).astype(int))
        if self.camera_position != self.path[-1]:
            self.path.append(self.camera_position)
        self.camera, mask = self.camera_frame()
        if self.follower.approaching_exit and np.linalg.norm(self.position - EXIT) <= EXIT_RADIUS:
            self.braking = True
        if self.braking:
            self.command = STOP
            self.finished = np.linalg.norm(self.velocity) <= STOP_SPEED_PX_PER_SECOND
            if self.finished:
                self.velocity.fill(0)
            cv2.circle(self.camera, (CAMERA_WIDTH // 2, CAMERA_HEIGHT // 2),
                       JUNCTION_CONFIRM_RADIUS_PX, (255, 180, 70), 1, cv2.LINE_AA)
            return
        gray = cv2.cvtColor(self.camera, cv2.COLOR_BGR2GRAY)
        self.command = self.follower.follow_line(self.camera, mask, gray, self.sim_time)
        self.follower.draw_motion(self.camera, self.command)

    def advance_motion(self):
        # The previous RC command stays active until this interval's camera frame is processed.
        requested = np.array((self.command[0], self.command[2])) * PIXELS_PER_SECOND_PER_RC
        decay = exp(-STEP_SECONDS / VELOCITY_RESPONSE_SECONDS)
        difference = self.velocity - requested
        displacement = requested * STEP_SECONDS + difference * VELOCITY_RESPONSE_SECONDS * (1 - decay)
        self.velocity = requested + difference * decay
        height, width = self.course.shape[:2]
        next_position = self.position + displacement
        self.position = np.clip(next_position, (0, 0), (width - 1, height - 1))
        self.velocity[next_position != self.position] = 0

    def display(self, paused):
        overview = self.course.copy()
        x, y = self.camera_position
        half_width, half_height = self.view_half_size
        if len(self.path) > 1:
            cv2.polylines(overview, [np.asarray(self.path, dtype=np.int32)], False, (185, 75, 0), 4, cv2.LINE_AA)
        cv2.rectangle(overview, (x - half_width, y - half_height),
                      (x + half_width, y + half_height), (210, 97, 0), 4, cv2.LINE_AA)
        cv2.circle(overview, (x, y), 8, (210, 97, 0), -1, cv2.LINE_AA)

        camera = cv2.resize(self.camera, (512, 384), interpolation=cv2.INTER_AREA)
        overview = cv2.resize(overview, (594, 334), interpolation=cv2.INTER_AREA)
        canvas = np.full((564, 1152, 3), (26, 27, 31), dtype=np.uint8)
        canvas[47:431, 16:528] = camera
        canvas[47:381, 542:1136] = overview
        leg = self.follower.plan.legs[self.follower.leg_index]
        status = 'Reached exit' if self.finished else f'Next: {leg.end}'
        if paused and not self.finished:
            status = f'Paused | {status}'
        if self.braking and not self.finished:
            status = 'Braking at exit'
        if self.sim_time and not self.follower.has_line and not self.braking:
            status += f' | {self.follower.recovery_status}'
        for label, position, scale in (
            (f'Drone camera | {self.zoom:.2f}x', (16, 32), 0.7),
            ('Course map', (542, 32), 0.7),
            (f'{self.follower.route.title()} | {status}', (16, 514), 0.55),
            (f'RC LR/FB/UD/YAW {self.command}  |  {self.sim_time:.1f} s', (542, 412), 0.55),
            (f'Simulated speed {np.linalg.norm(self.velocity):.1f} px/s', (542, 441), 0.55),
            ('Space start / pause    W / S zoom    G gingerbread    N snorlax    R restart    Q / Esc quit',
             (16, 543), 0.55),
        ):
            cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (235, 235, 235), 1, cv2.LINE_AA)
        return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=TREE_ROUTES, default='ginger')
    args = parser.parse_args()
    course = cv2.imread(str(COURSE_IMAGE))
    if course is None:
        parser.error(f'Course image missing: {COURSE_IMAGE}')
    sim = Phase2Simulator(course, args.route, exclusions=COURSE_EXCLUSIONS.get(COURSE_IMAGE.name, ()))
    paused = True
    next_tick = monotonic()
    try:
        cv2.imshow(WINDOW, sim.display(paused))
        while True:
            key = cv2.waitKey(15) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            key = chr(key).lower()
            now = monotonic()
            if key in ('r', 'g', 'n'):
                route = {'g': 'ginger', 'n': 'snorlax'}.get(key, sim.follower.route)
                sim.reset(route)
                paused = True
                cv2.imshow(WINDOW, sim.display(paused))
            elif key in ('w', 's'):
                sim.change_zoom(1 if key == 'w' else -1)
                cv2.imshow(WINDOW, sim.display(paused))
            elif key == ' ' and not sim.finished:
                paused = not paused
                next_tick = now
                cv2.imshow(WINDOW, sim.display(paused))
            if not paused and not sim.finished and now >= next_tick:
                sim.tick()
                next_tick = now + STEP_SECONDS
                cv2.imshow(WINDOW, sim.display(paused))
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
