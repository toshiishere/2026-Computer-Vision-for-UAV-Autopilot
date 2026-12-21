"""YOLOv7 doll recognition and frame voting for the wall route."""
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np

from .config import (
    DOLL_CONFIDENCE, DOLL_HORIZONTAL_MARGIN, DOLL_IMAGE_SIZE, DOLL_SAMPLE_INTERVAL,
    DOLL_VOTE_LIMIT,
)

ROUTE_BY_LABEL = {'snorlax': 'snorlax', 'gingerbread_man': 'ginger'}
VOTE_BY_ROUTE = {'ginger': 1, 'snorlax': -1}


class YoloDollDetector:
    def __init__(self, weights, yolov7_path):
        if not weights.is_file():
            raise FileNotFoundError(f'YOLOv7 weights missing: {weights}')
        if not (yolov7_path / 'models' / 'yolo.py').is_file():
            raise FileNotFoundError(f'YOLOv7 checkout missing: {yolov7_path}. Set --yolov7-dir.')
        sys.path.insert(0, str(yolov7_path.resolve()))
        import torch
        from utils.datasets import letterbox
        from utils.general import non_max_suppression

        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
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
        route, _ = self.detect_with_position(crop)
        return route

    def detect_with_position(self, crop):
        image, ratio, padding = self.letterbox(crop, self.image_size, stride=self.stride)
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(rgb).to(self.device).float().div_(255).unsqueeze(0)
            prediction = self.model(tensor)[0]
            boxes = self.non_max_suppression(
                prediction, DOLL_CONFIDENCE, classes=self.classes)[0]
            if len(boxes):
                detection = boxes[boxes[:, 4].argmax()]
                index = int(detection[5].item())
                coordinates = detection[:4].detach().cpu().numpy()
                center_x = (float((coordinates[0] + coordinates[2]) / 2) - padding[0]) / ratio[0]
                return self.routes[index], float(np.clip(center_x, 0, crop.shape[1]))
        return None, None


class DollVote:
    """Run one inference at a time and use the sign of a bounded vote counter."""
    def __init__(self, detector, executor=None):
        self.detector = detector
        self.owns_executor = executor is None
        self.executor = executor if executor is not None else ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='doll')
        self.pending = None
        self.pending_with_position = False
        self.forced_route = None
        self.reset()

    def reset(self):
        self.counter = DOLL_VOTE_LIMIT * VOTE_BY_ROUTE.get(self.forced_route, 0)
        self.discard_pending = self.pending is not None
        self.next_sample = 0.0
        self.target_route = self.target_center_x = self.target_time = None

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

    def update(self, frame, marker_corners, now, *, full_frame=False, with_position=False):
        if self.detector is None or (self.forced_route is not None and not with_position):
            return False
        detection_updated = False
        if self.pending is not None and self.pending.done():
            if self.pending_with_position:
                route, self.target_center_x = self.pending.result()
                self.target_route, self.target_time = route, now
                detection_updated = True
            else:
                route = self.pending.result()
            self.pending = None
            if not self.discard_pending and self.forced_route is None:
                self.counter = max(-DOLL_VOTE_LIMIT, min(
                    DOLL_VOTE_LIMIT, self.counter + VOTE_BY_ROUTE.get(route, 0)))
            self.discard_pending = False
        if self.pending is not None or now < self.next_sample:
            return detection_updated
        crop = frame
        if not full_frame:
            if marker_corners is None:
                return detection_updated
            points = np.asarray(marker_corners).reshape(4, 2)
            left, top = points.min(axis=0)
            right, bottom = points.max(axis=0)
            margin = DOLL_HORIZONTAL_MARGIN * max(right - left, bottom - top)
            x0 = max(0, int(left - margin))
            x1 = min(frame.shape[1], int(right + margin))
            y0 = max(0, int(bottom))
            crop = frame[y0:, x0:x1]
        self.next_sample = now + DOLL_SAMPLE_INTERVAL
        if crop.size:
            self.pending_with_position = with_position
            detect = self.detector.detect_with_position if with_position else self.detector.detect
            self.pending = self.executor.submit(detect, crop.copy())
        return detection_updated
