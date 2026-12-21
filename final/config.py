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
ARUCO_ALIGN_POSITION_DEADBAND = 15.0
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
FACE_CENTER_TOLERANCE_CM = 20.0
FACE_DISTANCE_TOLERANCE_CM = 15.0
FACE_APPROACH_MAX_SPEED = 20

# Phase 1: board crossing and wall entry alignment.
WALL_ENTRY_MARKER_ID = 1  # Also used for Phase 2 entry.
WALL_ENTRY_ALIGN_VERTICAL_DEADBAND_CM = 30.0
WALL_ENTRY_ALIGN_IN_TOLERANCE_GAIN = 0.5  # PID multiplier when all ID 1 axes are within tolerance.
WALL_ENTRY_DOLL_SEARCH_DISTANCE_CM = 200.0
WALL_ENTRY_FINAL_ALIGN_DISTANCE_CM = 80.0
WALL_ENTRY_ALIGN_HOLD_FRAMES = 5
WALL_ENTRY_DOLL_VOTE_THRESHOLD = 5  # A decision requires the absolute vote to exceed this.
WALL_ENTRY_FACE_DISTANCE_CM = 150.0
WALL_ENTRY_FACE_HEIGHT_CM = 175.0
WALL_ENTRY_FACE_HEIGHT_TOLERANCE_CM = 15.0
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
BOARD_HEIGHT_TOLERANCE_CM = 10.0
BOARD_VERTICAL_SPEED_LIMIT = 60
BOARD_HEIGHT_KP = 1.5
LINE_VERTICAL_SPEED_SCALE = 1.5
# Phase 1 marker PID gains (P, I, D), in lateral, forward, yaw, vertical order.
WALL_ENTRY_ALIGN_GAINS = ((0.60, 0.0, 0.04), (0.55, 0.0, 0.04),
                          (0.35, 0.0, 0.035), (0.60, 0.0, 0.05))
WALL_ENTRY_ALIGN_DERIVATIVE_FILTER_SECONDS = 0.12
WALL_ENTRY_RECOVERY_BACK_SPEED = 10
WALL_ENTRY_RECOVERY_DOWN_SPEED = 20
DOLL_WEIGHTS_PATH = Path(__file__).resolve().with_name('selfmade.pt')
DOLL_YOLOV7_PATH = Path(__file__).resolve().with_name('yolov7')
YOLO_CONFIDENCE_THRESHOLD = 0.5  # Minimum YOLO detection confidence on a 0-1 scale.
DOLL_IMAGE_SIZE = 416
DOLL_HORIZONTAL_MARGIN = 2.0  # Marker widths on each side of the crop.
DOLL_VOTE_LIMIT = 10
DOLL_SAMPLE_INTERVAL = 0.12

# Phase 2: wall line following and exit alignment
PHASE2_ARUCO_ALIGNMENT_DISTANCE_CM = 80.0
WALL_EXIT_MARKER_ID = 2
GAUSSIAN_BLUR_SIZE = 5
BLACK_THRESHOLD = 75
MIN_LINE_WIDTH = 11  # Tune using the original camera resolution.
# Reference tape measured 22 px at 100 cm. Projected width scales inversely with distance.
JUNCTION_REFERENCE_TAPE_WIDTH_PX = 22.0 * 100.0 / PHASE2_ARUCO_ALIGNMENT_DISTANCE_CM
MOVE_SPEED = 20
JUNCTION_APPROACH_KP = 0.30  # RC speed per camera pixel outside the junction arrival circle.
HORIZONTAL_LINE_TOLERANCE_DEG = 12
VERTICAL_LINE_TOLERANCE_DEG = 14
DIAGONAL_LINE_TOLERANCE_DEG = 28
DIAGONAL_AXIS_MARGIN_DEG = 15
DEFAULT_ROUTE = "ginger"  # Used for direct Phase 2 practice without a route.
TOF_MAX_GAP = 0.8         # s between fresh telemetry packets
TOF_MIN_VALID = 1.0      # cm
TOF_MAX_VALID = 300.0    # cm; tune to sensor/room
FLOOR_REFERENCE_PACKETS = 3
MIN_FLIGHT_TOF = 30.0    # cm; inhibit downward RC near the floor
LINE_RECOVERY_SPEED = 10
LINE_RECOVERY_TIMEOUT_SECONDS = 1.5

# Shared vertical control for wall exit and landing approach.
LOW_FLIGHT_HEIGHT_TOLERANCE_CM = 10.0
LOW_FLIGHT_VERTICAL_SPEED_LIMIT = 30
LOW_FLIGHT_HEIGHT_KP = 1.0

# Phase 3: back away from the Phase 2 exit marker, then turn right.
WALL_EXIT_BACKOFF_HEIGHT_CM = 130.0
WALL_EXIT_BACKOFF_DISTANCE_CM = 370.0
WALL_EXIT_BACKOFF_SPEED = 30
WALL_EXIT_BACKOFF_TIMEOUT_SECONDS = 60.0
WALL_EXIT_PRE_TURN_DESCENT_TOF_CM = 110.0 # either see a face or reach this height, turn right
WALL_EXIT_PRE_TURN_DESCENT_SPEED = 20
WALL_EXIT_TURN_DEGREES = 90
WALL_EXIT_TURN_TIMEOUT_SECONDS = 24
UNDER_BOARD_SEARCH_BACK_SPEED = 20
UNDER_BOARD_SEARCH_TIMEOUT_SECONDS = 24
PHASE3_ID3_IN_TOLERANCE_GAIN = 0.5

# Phase 4: align, descend, pass beneath the board, and select a landing marker.
LOW_FLIGHT_HEIGHT_CM = 50.0
UNDER_BOARD_MARKER_ID = 3
UNDER_BOARD_ALIGNMENT_DISTANCE_CM = 85.0
UNDER_BOARD_ALIGNMENT_HOLD_FRAMES = 5
UNDER_BOARD_ALIGNMENT_HEIGHT_OFFSET_CM = 20.0  # Camera target below ID 3.
UNDER_BOARD_ALIGNMENT_HEIGHT_TOLERANCE_CM = 5.0
UNDER_BOARD_ALIGNMENT_POSITION_TOLERANCE_CM = 5.0
UNDER_BOARD_ALIGNMENT_YAW_TOLERANCE_DEG = 5.0
LANDING_PASS_DISTANCE_CM = 130  # Forward X distance in cm for the under-board go_xyz move.
LANDING_PASS_SPEED_CM_S = 50
LANDING_PASS_TIMEOUT_SECONDS = 30
LANDING_APPROACH_HEIGHT_CM = 150.0
LANDING_MARKER_ID = 4
LANDING_ALIGNMENT_DISTANCE_CM = 50.0
PHASE4_ALIGNMENT_PID_GAIN_SCALE = 0.5  # Multiplier for all ID 4 PID gains below.
LANDING_ALIGN_PID_GAINS = (
    (1.0, 0.0, 0.1),  # Left/right (P, I, D).
    (1.0, 0.0, 0.0),  # Forward/back (P, I, D).
    (ARUCO_ALIGN_YAW_KP, 0.02, 0.1),  # Yaw, active only when its speed limit is above zero.
    (1.0, 0.1, 0.1),   # Marker-relative vertical gains; landing height uses barometer hold.
)
LANDING_PAIR_HOLD_FRAMES = 3
LANDING_TARGET_LOST_FRAMES = 3
LANDING_SEARCH_BACK_SPEED = 5
LANDING_SEARCH_YAW_SPEED = 5
LANDING_ALIGN_MAX_YAW_SPEED = 0
