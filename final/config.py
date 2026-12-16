"""Tunable settings for the final mission."""
from pathlib import Path


# Main flight loop and recording
CALIBRATION_PATH = Path(__file__).resolve().with_name('camera.xml')
FRAME_TIMEOUT = 0.3
MANUAL_TIMEOUT = 0.3
MANUAL_CONTROL_SPEED = 20
RECORD_DIRECTORY = Path(__file__).resolve().parents[1] / 'record'
RECORD_FPS = 25
KEY_DISPLAY_SECONDS = 1.0

# ArUco detection, masks, and alignment
ARUCO_MARKER_SIZE_CM = 15.0
ARUCO_ALIGN_DISTANCE_CM = 100.0
ARUCO_ALIGN_POSITION_DEADBAND = 3.0
ARUCO_ALIGN_VERTICAL_DEADBAND = 3.0
ARUCO_ALIGN_YAW_DEADBAND = 3.0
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

# Face measurements shared by Phases 1 and 3
FACE_WIDTH_CM = 14.0
FACE_HEIGHT_CM = 18.0
FACE_WIDTH_RATIO = 0.75
FACE_HEIGHT_RATIO = 0.95

# Phase 1: face approach and wall entry alignment
WALL_ENTRY_MARKER_ID = 2  # Also used for Phase 2 entry.
FACE_APPROACH_KP = 0.5
FACE_TARGET_DISTANCE_CM = 150.0
FACE_DISTANCE_TOLERANCE_CM = 10.0
FACE_CENTER_TOLERANCE_CM = 8.0
FACE_HOLD_FRAMES = 3
FACE_APPROACH_MAX_SPEED = 20
FACE_CLEARANCE_CM = 10.0
FACE_CLIMB_SPEED = 15
FACE_CLIMB_TIMEOUT_SECONDS = 6.0

# Phase 2: wall line following and exit alignment
WALL_EXIT_MARKER_ID = 4
HORIZONTAL_OVERLAY_SIZE = 31
GAUSSIAN_BLUR_SIZE = 5
BLACK_THRESHOLD = 75
MIN_LINE_WIDTH = 15  # Tune using the original camera resolution.
DEBUG_PREPROCESSING = False
RADIUS = 100
DETECTION_RANGE = 270
CLUSTER_GAP = 25 # Maximum gap within a group (degrees)
MIN_CLUSTER_POINTS = 3
MOVE_SPEED = 10
DEFAULT_ROUTE = "ginger"  # Can be overridden with main.py --route.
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
TOF_MAX_PLATEAU = 0.75    # s without a new lower reading
TOF_MAX_GAP = 0.4         # s between fresh telemetry packets
TOF_MIN_VALID = 1.0      # cm
TOF_MAX_VALID = 300.0    # cm; tune to sensor/room
MIN_FLIGHT_TOF = 30.0    # cm; inhibit downward RC near the floor
LINE_SEARCH_UP_SPEED = 10

# Phase 3: reverse over the table, then align with the face.
TABLE_FLIGHT_HEIGHT_CM = 150.0
TABLE_HEIGHT_TOLERANCE_CM = 5.0
TABLE_REVERSE_SPEED = 12
TABLE_VERTICAL_SPEED_LIMIT = 20
TABLE_HEIGHT_KP = 0.55
TABLE_TOF_DROP_CM = 25.0
TABLE_FLOOR_TOLERANCE_CM = 12.0
TABLE_CONFIRM_PACKETS = 3
TABLE_PHASE_TIMEOUT_SECONDS = 30.0
TABLE_FACE_DISTANCE_CM = 100.0

# Phase 4: landing alignment
LANDING_MARKER_ID = 3
LANDING_ALIGNMENT_DISTANCE_CM = 50.0
