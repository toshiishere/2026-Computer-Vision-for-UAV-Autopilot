"""YOLOv7 doll recognition and frame voting for the wall route."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import sys

import cv2
import numpy as np

from .config import (
    DOLL_HORIZONTAL_MARGIN, DOLL_IMAGE_SIZE, DOLL_SAMPLE_INTERVAL, DOLL_VOTE_LIMIT,
    FRAME_TIMEOUT, YOLO_CONFIDENCE_THRESHOLD,
)

ROUTE_BY_LABEL = {'snorlax': 'snorlax', 'gingerbread_man': 'ginger'}
VOTE_BY_ROUTE = {'ginger': 1, 'snorlax': -1}


@dataclass(frozen=True)
class DollDetection:
    route: str
    confidence: float
    box: tuple[int, int, int, int]


def draw_detections(frame, detections, origin=(0, 0)):
    ox, oy = origin
    for index, detection in reversed(list(enumerate(detections))):
        x0, y0, x1, y1 = detection.box
        top_left = x0 + ox, y0 + oy
        bottom_right = x1 + ox, y1 + oy
        color = (0, 165, 255) if detection.route == 'ginger' else (255, 220, 0)
        cv2.rectangle(frame, top_left, bottom_right, color, 3 if index == 0 else 1)
        name = 'Gingerbread man' if detection.route == 'ginger' else 'Snorlax'
        label = f'{name} {detection.confidence:.0%}'
        label_pos = top_left[0], max(16, top_left[1] - 5)
        cv2.putText(frame, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


class YoloDollDetector:
    def __init__(self, weights, yolov7_path):
        if not weights.is_file():
            raise FileNotFoundError(f'YOLOv7 weights missing: {weights}')
        if not (yolov7_path / 'models' / 'yolo.py').is_file():
            raise FileNotFoundError(f'YOLOv7 checkout missing: {yolov7_path}. Set --yolov7-dir.')
        sys.path.insert(0, str(yolov7_path.resolve()))
        import torch
        from utils.datasets import letterbox
        from utils.general import non_max_suppression, scale_coords

        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cpu':
            torch.set_num_threads(min(2, torch.get_num_threads()))
        # The local YOLOv7 checkpoint stores a serialized model. Load trusted weights only.
        checkpoint = torch.load(weights, map_location=self.device, weights_only=False)
        model = checkpoint.get('ema')
        self.model = (checkpoint['model'] if model is None else model).float().eval()
        self.stride = int(self.model.stride.max())
        self.image_size = ((DOLL_IMAGE_SIZE + self.stride - 1) // self.stride) * self.stride
        names = self.model.names
        names = names.items() if isinstance(names, dict) else enumerate(names)
        self.routes = {int(index): ROUTE_BY_LABEL[name.lower()]
                       for index, name in names if name.lower() in ROUTE_BY_LABEL}
        if set(self.routes.values()) != set(ROUTE_BY_LABEL.values()):
            raise ValueError('YOLOv7 weights must contain snorlax and gingerbread_man classes')
        self.classes = list(self.routes)
        self.detect(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))

    def detect(self, crop):
        image, ratio, padding = self.letterbox(crop, self.image_size, stride=self.stride)
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(rgb).to(self.device).float().div_(255).unsqueeze(0)
            prediction = self.model(tensor)[0]
            boxes = self.non_max_suppression(
                prediction, conf_thres=YOLO_CONFIDENCE_THRESHOLD, classes=self.classes)[0]
            if not len(boxes):
                return []
            self.scale_coords(image.shape[:2], boxes[:, :4], crop.shape[:2], (ratio, padding))
            rows = boxes.cpu().tolist()
        detections = [DollDetection(self.routes[int(index)], confidence, tuple(round(v) for v in xyxy))
                      for *xyxy, confidence, index in rows]
        return sorted(detections, key=lambda detection: detection.confidence, reverse=True)


class DollVote:
    """Run one inference at a time and use the sign of a bounded vote counter."""
    def __init__(self, detector, executor=None):
        self.detector = detector
        self.owns_executor = executor is None
        self.executor = executor if executor is not None else ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='doll')
        self.pending = None
        self.forced_route = None
        self.reset()

    def reset(self):
        self.counter = DOLL_VOTE_LIMIT * VOTE_BY_ROUTE.get(self.forced_route, 0)
        self.discard_pending = self.pending is not None
        self.next_sample = 0.0
        self.detections = []
        self.detected_at = None
        self.detection_origin = (0, 0)

    def force_route(self, route):
        self.forced_route = route
        self.reset()

    @property
    def route(self):
        if self.counter > 0:
            return 'ginger'
        if self.counter < 0:
            return 'snorlax'
        return None

    def close(self):
        if self.owns_executor:
            self.executor.shutdown(cancel_futures=True)

    def draw(self, frame, now):
        if self.detected_at is not None and now - self.detected_at <= FRAME_TIMEOUT:
            draw_detections(frame, self.detections, self.detection_origin)

    def update(self, frame, marker_corners, now, *, full_frame=False):
        if self.forced_route is not None or self.detector is None:
            return
        if self.pending is not None and self.pending.done():
            detections = self.pending.result()
            self.pending = None
            if not self.discard_pending:
                self.detections = detections
                self.detected_at, self.detection_origin = self.pending_sample
                route = detections[0].route if detections else None
                self.counter = max(-DOLL_VOTE_LIMIT, min(
                    DOLL_VOTE_LIMIT, self.counter + VOTE_BY_ROUTE.get(route, 0)))
            self.discard_pending = False
        if self.pending is not None or now < self.next_sample:
            return
        crop = frame
        origin = (0, 0)
        if not full_frame:
            if marker_corners is None:
                return
            points = np.asarray(marker_corners).reshape(4, 2)
            left, top = points.min(axis=0)
            right, bottom = points.max(axis=0)
            margin = DOLL_HORIZONTAL_MARGIN * max(right - left, bottom - top)
            x0 = max(0, int(left - margin))
            x1 = min(frame.shape[1], int(right + margin))
            y0 = max(0, int(bottom))
            crop = frame[y0:, x0:x1]
            origin = x0, y0
        self.next_sample = now + DOLL_SAMPLE_INTERVAL
        if crop.size:
            self.pending_sample = now, origin
            self.pending = self.executor.submit(self.detector.detect, crop.copy())
