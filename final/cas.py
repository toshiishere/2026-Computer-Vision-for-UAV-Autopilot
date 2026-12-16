"""Frontal face detection and distance from a calibrated camera frame."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import (
    FACE_HEIGHT_RATIO, FACE_WIDTH_CM, FACE_WIDTH_RATIO,
)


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
        cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(str(cascade_path))
        if self.cascade.empty():
            raise RuntimeError(f'Cannot load face cascade: {cascade_path}')

    def measure_box(self, box):
        x, y, width, height = map(float, box)
        center_x, center_y = x + width / 2, y + height / 2
        half_width = width * FACE_WIDTH_RATIO / 2
        top_y = center_y - height * FACE_HEIGHT_RATIO / 2
        points = np.array([[center_x - half_width, center_y],
                           [center_x + half_width, center_y],
                           [center_x, center_y], [center_x, top_y]], dtype=np.float64)
        left, right, center, top = cv2.undistortPoints(
            points.reshape(-1, 1, 2), self.intrinsic, self.distortion).reshape(-1, 2)
        # Normalized width equals undistorted pixel width divided by focal length.
        normalized_width = abs(right[0] - left[0])
        if not np.all(np.isfinite([left, right, center, top])) or normalized_width <= 0:
            return None
        distance = FACE_WIDTH_CM / normalized_width
        return FaceMeasurement(distance, center[0] * distance, center[1] * distance,
                               top[1] * distance)

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(boxes) == 0:
            return None
        box = max(boxes, key=lambda rect: int(rect[2]) * int(rect[3]))
        measurement = self.measure_box(box)
        if measurement is not None:
            x, y, width, height = map(int, box)
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 255), 2)
        return measurement
