"""Preview and record the Tello camera on the ground. Press Q or Esc to quit."""
import argparse
from math import isfinite
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from final.aruco_alignment import ArucoVision, load_calibration
from final.config import ARUCO_MARKER_SIZE_CM, CALIBRATION_PATH, DOLL_WEIGHTS_PATH, DOLL_YOLOV7_PATH
from final.doll_vision import YoloDollDetector, draw_detections
from final.recording import RunRecording


def draw_marker_distance(frame, vision, marker_id):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pose, corners, ids = vision.detect(gray, marker_id, monotonic())
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    label = f'Looking for ArUco ID {marker_id}'
    if pose is not None:
        rotation_vector, position = pose
        if np.all(np.isfinite(rotation_vector)) and np.all(np.isfinite(position)) and position[2] > 0:
            rotation, _ = cv2.Rodrigues(rotation_vector)
            distance = abs(float(np.dot(position, rotation[:, 2])))
            label = f'ID {marker_id} | Perpendicular distance {distance:.1f} cm'
    cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marker-id', type=int, choices=range(250), metavar='ID',
                        help='Show the perpendicular distance to this ArUco marker (0–249).')
    parser.add_argument('--calibration', type=Path, default=CALIBRATION_PATH)
    parser.add_argument('--marker-size', type=float, default=ARUCO_MARKER_SIZE_CM)
    parser.add_argument('--yolo', action='store_true', help=f'Show YOLO detections from {DOLL_WEIGHTS_PATH.name}.')
    parser.add_argument('--yolov7-dir', type=Path, default=DOLL_YOLOV7_PATH)
    args = parser.parse_args()

    detector = None
    if args.yolo:
        try:
            detector = YoloDollDetector(DOLL_WEIGHTS_PATH, args.yolov7_dir)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(f'YOLO could not start: {error}')

    vision = None
    if args.marker_id is not None:
        if not isfinite(args.marker_size) or args.marker_size <= 0:
            parser.error('--marker-size must be positive and finite')
        intrinsic, distortion = load_calibration(args.calibration)
        vision = ArucoVision(intrinsic, distortion, args.marker_size)

    from djitellopy import Tello

    drone = Tello()
    window = f'Tello YOLO test - {DOLL_WEIGHTS_PATH.name}' if detector is not None else 'Tello camera test'
    recording = RunRecording('yolo_test' if detector is not None else 'camera_test')
    streaming = False
    last_display = None
    try:
        drone.connect()
        drone.streamon()
        streaming = True
        reader = drone.get_frame_read()
        cv2.namedWindow(window)
        cv2.imshow(window, np.zeros((480, 640, 3), dtype=np.uint8))
        previous = None
        while True:
            key = cv2.waitKey(20) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            source = reader.frame
            if source is None or not source.size or source is previous:
                continue
            previous = source
            frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
            if detector is not None:
                draw_detections(frame, detector.detect(frame))
            if vision is not None:
                draw_marker_distance(frame, vision, args.marker_id)
            cv2.imshow(window, frame)
            recording.write(frame, monotonic())
            last_display = frame
    except KeyboardInterrupt:
        pass
    finally:
        try:
            try:
                if last_display is not None:
                    recording.write(last_display, monotonic(), last=True)
            finally:
                recording.close()
        finally:
            try:
                if streaming:
                    drone.streamoff()
            finally:
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
