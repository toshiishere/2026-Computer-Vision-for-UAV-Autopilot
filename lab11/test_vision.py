"""Offline checks: python -m unittest lab11.test_vision"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lab11 import main
from lab11.christmax import ChristmasFollower, STOP


def marker_image(markers):
    image = np.full((720, 960, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    for marker_id, x, y, size in markers:
        marker = (cv2.aruco.generateImageMarker(dictionary, marker_id, size)
                  if hasattr(cv2.aruco, 'generateImageMarker')
                  else cv2.aruco.drawMarker(dictionary, marker_id, size))
        image[y:y + size, x:x + size] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return image


def vision():
    intrinsic = np.array([[900., 0., 480.], [0., 900., 360.], [0., 0., 1.]])
    return main.ArucoVision(intrinsic, np.zeros(5), 15.)


class MarkerMaskTests(unittest.TestCase):
    def test_all_ids_and_nearby_tape_are_excluded(self):
        frame = marker_image([(2, 200, 240, 140), (7, 650, 350, 180)])
        cv2.rectangle(frame, (660, 305), (810, 330), (0, 0, 0), -1)
        detector = vision()
        pose, _, ids = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 4, 0.)
        self.assertIsNone(pose)
        self.assertEqual(set(ids.flatten()), {2, 7})
        mask = detector.line_mask(frame.shape, 0.)
        self.assertEqual(int(mask[280, 260]), 0)
        self.assertEqual(int(mask[400, 700]), 0)
        self.assertEqual(int(mask[315, 700]), 0)
        self.assertEqual(int(mask[600, 50]), 255)

    def test_masked_marker_and_tape_produce_no_flight_command(self):
        frame = marker_image([(2, 650, 350, 180)])
        cv2.rectangle(frame, (660, 305), (810, 330), (0, 0, 0), -1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = vision()
        detector.detect(gray, 4, 0.)
        mask = detector.line_mask(frame.shape, 0.)
        for stage in (1, 2):
            follower = ChristmasFollower()
            follower.stage = stage
            self.assertEqual(follower.follow_line(frame.copy(), False, mask, gray), STOP)

    def test_real_route_still_followed_and_red_overlay_skips_marker(self):
        frame = marker_image([(2, 650, 350, 180)])
        cv2.line(frame, (480, 20), (480, 700), (0, 0, 0), 20)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = vision()
        detector.detect(gray, 4, 0.)
        follower = ChristmasFollower()
        command = follower.follow_line(frame, valid_mask=detector.line_mask(frame.shape, 0.), gray=gray)
        self.assertGreater(command[2], 0)
        self.assertEqual(tuple(frame[500, 480]), (0, 0, 255))
        self.assertEqual(tuple(frame[355, 655]), (0, 0, 0))

    def test_brief_missed_detection_holds_mask_but_never_pose(self):
        frame = marker_image([(2, 400, 280, 160)])
        detector = vision()
        detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 2, 0.)
        blank = np.full((720, 960), 255, np.uint8)
        pose, _, _ = detector.detect(blank, 2, .1)
        self.assertIsNone(pose)
        self.assertEqual(int(detector.line_mask(blank.shape, .1)[300, 450]), 0)
        self.assertTrue(np.all(detector.line_mask(blank.shape, .31) == 255))

    def test_scaled_detection_restores_pose_coordinates(self):
        frame = marker_image([(2, 400, 280, 160)])
        detector = vision()
        pose, corners, _ = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 2, 0.)
        self.assertIsNotNone(pose)
        self.assertGreater(pose[1][2], 0)
        np.testing.assert_allclose(corners[0].reshape(4, 2),
                                   [[400, 280], [559, 280], [559, 439], [400, 439]], atol=1.)
        self.assertAlmostEqual(float(pose[1][2]), 900. * 15 / 159, delta=1.)

    def test_full_scan_fallback_is_rate_limited(self):
        detector = vision()
        blank = np.full((720, 960), 255, np.uint8)
        with patch.object(detector, '_detect', return_value=([], None)) as detect:
            detector.detect(blank, 4, 0.)
            self.assertEqual(detect.call_count, 2)
            detector.detect(blank, 4, .1)
            self.assertEqual(detect.call_count, 3)
            detector.detect(blank, 4, .21)
            self.assertEqual(detect.call_count, 5)

    def test_bottom_margin_covers_off_center_paper(self):
        frame = marker_image([(2, 400, 280, 160)])
        detector = vision()
        detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 2, 0.)
        mask = detector.line_mask(frame.shape, 0.)
        self.assertEqual(int(mask[590, 480]), 0)  # Lower paper/tape outside old margin.
        self.assertEqual(int(mask[640, 480]), 255)
        self.assertEqual(int(mask[180, 480]), 255)  # Top margin is unchanged.


class DirectionHistoryTests(unittest.TestCase):
    def test_reverse_is_blocked_until_three_seconds_in_both_stages(self):
        up = np.full((720, 960, 3), 255, np.uint8)
        down = up.copy()
        cv2.line(up, (480, 0), (480, 360), (0, 0, 0), 20)
        cv2.line(down, (480, 360), (480, 719), (0, 0, 0), 20)
        for stage in (1, 2):
            follower = ChristmasFollower()
            follower.stage = stage
            self.assertGreater(follower.follow_line(up.copy(), False, now=0.)[2], 0)
            follower.history_angle = 180.  # Keep the reverse inside the sampling arc.
            self.assertEqual(follower.follow_line(down.copy(), False, now=2.99), STOP)
            self.assertLess(follower.follow_line(down.copy(), False, now=3.)[2], 0)
            follower.reset()
            self.assertFalse(follower.recent_directions)


class AlignmentTests(unittest.TestCase):
    def test_controller_is_nonblocking_and_preserves_tolerances(self):
        controller = main.AlignController()
        with patch('time.sleep', side_effect=AssertionError('Blocking PID')):
            self.assertEqual(controller.velocity((0, 0, 100), (0, 0, 1), 100, 0), (STOP, True))
            command, aligned = controller.velocity((10, 0, 100), (0, 0, 1), 100, 0)
        self.assertFalse(aligned)
        self.assertGreater(command[0], 0)
        self.assertTrue(all(abs(value) <= 30 for value in command))
        self.assertEqual(controller.velocity((0, 0, float('nan')), (0, 0, 1), 100, 0), (STOP, False))

    def test_pid_uses_elapsed_time_for_integral_and_derivative(self):
        pid = main.AlignmentPID(1., .2, .1)
        pid.initialize(0.)
        pid.prevError = 5.
        self.assertAlmostEqual(pid.update(7., .1), 9.14)


if __name__ == '__main__':
    unittest.main()
