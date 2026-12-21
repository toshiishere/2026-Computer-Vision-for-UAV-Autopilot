"""Run the trained Lab 9 YOLOv7 model on a video and save the result."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

if __package__ in (None, ""):
    from config import DOLL_YOLOV7_PATH
else:
    from .config import DOLL_YOLOV7_PATH

sys.path.insert(0, str(DOLL_YOLOV7_PATH))

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords
from utils.plots import plot_one_box


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input video path")
    parser.add_argument(
        "--output", type=Path, default=Path("lab9_output.mp4"), help="output video path"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "runs/train/yolov7-lab09-sam21/weights/best.pt",
        help="trained YOLOv7 weights",
    )
    parser.add_argument("--img-size", type=int, default=640, help="inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.65, help="NMS IoU threshold")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input video not found: {args.input}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = attempt_load(str(args.weights), map_location=device)
    model = model.half() if device.type == "cuda" else model.float()
    model.eval()
    names = model.module.names if hasattr(model, "module") else model.names
    colors = [np.random.default_rng(i).integers(0, 256, 3).tolist() for i in range(len(names))]
    stride = int(model.stride.max())

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {args.output}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            resized = letterbox(frame, args.img_size, stride=stride, auto=True)[0]
            image = resized[:, :, ::-1].transpose(2, 0, 1)
            image = np.ascontiguousarray(image)
            image = torch.from_numpy(image).to(device)
            image = image.half() if device.type == "cuda" else image.float()
            image /= 255.0
            image = image.unsqueeze(0)

            with torch.inference_mode():
                predictions = model(image)[0]
            detections = non_max_suppression(
                predictions, args.conf, args.iou, classes=None, agnostic=False
            )[0]

            if detections is not None and len(detections):
                detections[:, :4] = scale_coords(
                    image.shape[2:], detections[:, :4], frame.shape
                ).round()
                for *xyxy, confidence, class_id in reversed(detections):
                    class_index = int(class_id)
                    label = f"{names[class_index]} {confidence:.2f}"
                    plot_one_box(
                        xyxy,
                        frame,
                        label=label,
                        color=colors[class_index],
                        line_thickness=2,
                    )
            writer.write(frame)
    finally:
        capture.release()
        writer.release()

    print(f"Saved annotated video to {args.output}")


if __name__ == "__main__":
    main()
