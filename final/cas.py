"""Frontal face detection and distance from a calibrated camera frame."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import (
    FACE_APPROACH_KP, FACE_APPROACH_MAX_SPEED, FACE_HEIGHT_CM, FACE_HEIGHT_RATIO,
    FACE_WIDTH_CM, FACE_WIDTH_RATIO,
)


def face_correction(error, tolerance):
    if abs(error) <= tolerance:
        return 0
    speed = error * FACE_APPROACH_KP
    return round(max(-FACE_APPROACH_MAX_SPEED, min(FACE_APPROACH_MAX_SPEED, speed)))


@dataclass(frozen=True)
class FaceMeasurement:
    distance_cm: float
    right_cm: float
    down_cm: float
    top_down_cm: float


class FaceDistance:
    def __init__(self, intrinsic, distortion):
        self.intrinsic = intrinsic
        self.distortion = distortion
        half_model_width = FACE_WIDTH_CM / 2
        half_model_height = FACE_HEIGHT_CM / 2
        self.model_corners = np.array([
            [-half_model_width, -half_model_height, 0],
            [half_model_width, -half_model_height, 0],
            [half_model_width, half_model_height, 0],
            [-half_model_width, half_model_height, 0],
        ], dtype=np.float64)
        cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(str(cascade_path))
        if self.cascade.empty():
            raise RuntimeError(f'Cannot load face cascade: {cascade_path}')

    def measure_box(self, box):
        x, y, width, height = map(float, box)
        if not np.all(np.isfinite([x, y, width, height])) or min(width, height) <= 0:
            return None
        center_x, center_y = x + width / 2, y + height / 2
        half_width = width * FACE_WIDTH_RATIO / 2
        half_height = height * FACE_HEIGHT_RATIO / 2
        image_corners = np.array([
            [center_x - half_width, center_y - half_height],
            [center_x + half_width, center_y - half_height],
            [center_x + half_width, center_y + half_height],
            [center_x - half_width, center_y + half_height],
        ], dtype=np.float64)
        # Use the planar face model and corrected rectangle from the original demo.
        found, rotation_vector, translation = cv2.solvePnP(
            self.model_corners, image_corners, self.intrinsic, self.distortion,
            flags=cv2.SOLVEPNP_IPPE)
        if not found or not (np.all(np.isfinite(rotation_vector)) and np.all(np.isfinite(translation))):
            return None
        right, down, depth = map(float, translation.reshape(3))
        if depth <= 0:
            return None
        rotation, _ = cv2.Rodrigues(rotation_vector)
        top_down = down - rotation[1, 1] * FACE_HEIGHT_CM / 2
        return FaceMeasurement(depth, right, down, float(top_down))

    def detect_box(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(boxes) == 0:
            return None
        return max(boxes, key=lambda rect: int(rect[2]) * int(rect[3]))

    def detect(self, frame):
        box = self.detect_box(frame)
        if box is None:
            return None
        measurement = self.measure_box(box)
        if measurement is not None:
            x, y, width, height = map(int, box)
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 255), 2)
        return measurement
