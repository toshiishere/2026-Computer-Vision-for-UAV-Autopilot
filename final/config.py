"""Tunable settings for the final mission."""
from pathlib import Path


# Main flight loop and recording
CALIBRATION_PATH = Path(__file__).resolve().with_name('camera.xml')
FRAME_TIMEOUT = 0.6
MANUAL_TIMEOUT = 0.6
MANUAL_CONTROL_SPEED = 40
RC_HOVER_VERTICAL_OFFSET = 2
RECORD_DIRECTORY = Path(__file__).resolve().parents[1] / 'record'
RECORD_FPS = 25
KEY_DISPLAY_SECONDS = 1.0

# ArUco detection, masks, and alignment
ARUCO_MARKER_SIZE_CM = 15.0
ARUCO_ALIGN_DISTANCE_CM = 100.0
ARUCO_ALIGN_POSITION_DEADBAND = 5.0
ARUCO_ALIGN_VERTICAL_DEADBAND = 10.0
ARUCO_ALIGN_YAW_DEADBAND = 5.0
ARUCO_ALIGN_MAX_HORIZONTAL_SPEED = 30
ARUCO_ALIGN_MAX_VERTICAL_SPEED = 50
ARUCO_ALIGN_MAX_YAW_SPEED = 30
ARUCO_ALIGN_YAW_KP = 0.4
ARUCO_ALIGN_HOLD_FRAMES = 3
ARUCO_DETECTION_MAX_WIDTH = 640
ARUCO_FULL_SCAN_INTERVAL = 0.2  # Full-resolution fallback for small/missed markers.
ARUCO_MASK_PADDING = 0.6  # Extra margin on EACH side, relative to marker size.
ARUCO_MASK_BOTTOM_PADDING = 1.1  # Marker sits high on A4; include lower paper/tape.
ARUCO_MASK_MIN_PADDING = 12  # Pixels at the original camera resolution.
ARUCO_MASK_HOLD = 0.3  # Retain exclusions briefly across missed detections.

# Face measurements and centering shared by Phases 1 and 3
FACE_WIDTH_CM = 14.0
FACE_HEIGHT_CM = 18.0
FACE_WIDTH_RATIO = 0.75
FACE_HEIGHT_RATIO = 0.95
FACE_APPROACH_KP = 0.5
FACE_CENTER_TOLERANCE_CM = 10.0
FACE_DISTANCE_TOLERANCE_CM = 10.0
FACE_APPROACH_MAX_SPEED = 20

# Phase 1: board crossing and wall entry alignment.
WALL_ENTRY_MARKER_ID = 1  # Also used for Phase 2 entry.
WALL_ENTRY_FACE_DISTANCE_CM = 150.0
WALL_ENTRY_FACE_HEIGHT_CM = 175.0
WALL_ENTRY_FACE_HEIGHT_TOLERANCE_CM = 5.0
WALL_ENTRY_FACE_MEDIAN_FRAMES = 9
# Printed face at 150 cm, measured in nine frames ending at 00:20 in
# final_2026-12-18_17-55-50_176801.mp4. The unscaled median was 173.757 cm.
WALL_ENTRY_FACE_SCALE = 0.8632747352
WALL_ENTRY_FACE_PID_GAINS = (0.40, 0.02, 0.06)  # P, I, D for forward/backward.
WALL_ENTRY_FACE_HEIGHT_PID_GAINS = (0.55, 0.02, 0.08)  # P, I, D for ToF altitude.
WALL_ENTRY_FACE_PID_DERIVATIVE_FILTER_SECONDS = 0.20
WALL_ENTRY_FACE_PID_INTEGRAL_LIMIT = 150.0  # cm*s, or at most 3 RC at the default I gain.
BOARD_FLIGHT_HEIGHT_CM = 210.0
BOARD_CROSS_SPEED = 20
BOARD_CROSS_TIMEOUT_SECONDS = 60.0
BOARD_CLIMB_TIMEOUT_SECONDS = 60.0
BOARD_HEIGHT_TOLERANCE_CM = 5.0
BOARD_VERTICAL_SPEED_LIMIT = 50
BOARD_HEIGHT_KP = 1.0
# Phase 1 marker PID gains (P, I, D), in lateral, forward, yaw, vertical order.
WALL_ENTRY_ALIGN_GAINS = ((0.60, 0.0, 0.04), (0.55, 0.0, 0.04),
                          (0.35, 0.0, 0.035), (0.60, 0.0, 0.05))
WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS = 0.12
WALL_ENTRY_RECOVERY_SECONDS = 0.75
WALL_ENTRY_RECOVERY_BACK_SPEED = 10
WALL_ENTRY_RECOVERY_DOWN_SPEED = 10
DOLL_WEIGHTS_PATH = Path(__file__).resolve().with_name('best.pt')
DOLL_YOLOV7_PATH = Path(__file__).resolve().parents[2] / 'yolov7'
DOLL_CONFIDENCE = 0.25
DOLL_IMAGE_SIZE = 416
DOLL_HORIZONTAL_MARGIN = 2.0  # Marker widths on each side of the crop.
DOLL_VOTE_LIMIT = 10
DOLL_SAMPLE_INTERVAL = 0.12

# Phase 2: wall line following and exit alignment
WALL_EXIT_MARKER_ID = 2
HORIZONTAL_OVERLAY_SIZE = 31
GAUSSIAN_BLUR_SIZE = 5
BLACK_THRESHOLD = 75
MIN_LINE_WIDTH = 11  # Tune using the original camera resolution.
DEBUG_PREPROCESSING = False
RADIUS = 120
DETECTION_RANGE = 270
CLUSTER_GAP = 25 # Maximum gap within a group (degrees)
MIN_CLUSTER_POINTS = 3
MOVE_SPEED = 15
DEFAULT_ROUTE = "ginger"  # Used for direct Phase 2 practice without a route.
ROUTE_ORIENTATION = {"snorlax": 135.0, "ginger": 45.0}
ANGLE_TOLERANCE = 10.0
HORIZONTAL_TOLERANCE = 15.0  # Local line tangent within 15 degrees of horizontal.
INITIAL_ANGLE = 270.0  # Up in image coordinates; restored whenever following restarts.
REVERSE_BLOCK_SECONDS = 3.0
REVERSE_TOLERANCE = 30.0  # Reject candidates near the opposite of recent headings.
DESCENT_SECONDS = 5.0
TOF_MIN_TOTAL_DROP = 5.0  # cm over the descent interval
TOF_DROP_STEP = 1.0       # cm; tolerate quantization and sensor noise
TOF_RISE_TOLERANCE = 2.0  # cm
TOF_MAX_PLATEAU = 1.5     # s without a new lower reading
TOF_MAX_GAP = 0.8         # s between fresh telemetry packets
TOF_MIN_VALID = 1.0      # cm
TOF_MAX_VALID = 300.0    # cm; tune to sensor/room
FLOOR_REFERENCE_PACKETS = 3
MIN_FLIGHT_TOF = 30.0    # cm; inhibit downward RC near the floor
LINE_SEARCH_UP_SPEED = 10

# Shared vertical control for wall exit and landing approach.
LOW_FLIGHT_HEIGHT_TOLERANCE_CM = 10.0
LOW_FLIGHT_VERTICAL_SPEED_LIMIT = 20
LOW_FLIGHT_HEIGHT_KP = 1.0

# Phase 3: back away from the Phase 2 exit marker, then turn right.
WALL_EXIT_BACKOFF_HEIGHT_CM = 150.0
WALL_EXIT_BACKOFF_DISTANCE_CM = 350.0
WALL_EXIT_BACKOFF_SPEED = 30
WALL_EXIT_BACKOFF_TIMEOUT_SECONDS = 60.0
WALL_EXIT_TURN_DEGREES = 90
WALL_EXIT_TURN_TIMEOUT_SECONDS = 24
WALL_EXIT_POST_TURN_BACKOFF_CM = 100
WALL_EXIT_POST_TURN_TIMEOUT_SECONDS = 24

# Phase 4: align, descend, pass beneath the board, and select a landing marker.
LOW_FLIGHT_HEIGHT_CM = 50.0
UNDER_BOARD_MARKER_ID = 3
UNDER_BOARD_ALIGNMENT_DISTANCE_CM = 100.0
LANDING_PASS_DISTANCE_CM = 150
LANDING_PASS_TIMEOUT_SECONDS = 30
LANDING_APPROACH_HEIGHT_CM = 150.0
LANDING_MARKER_ID = 4
LANDING_ALIGNMENT_DISTANCE_CM = 50.0
