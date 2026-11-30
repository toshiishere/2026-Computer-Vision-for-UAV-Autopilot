
import cv2
import time
import numpy as np

# ==============================
# Parameters
# ==============================

HEIGHT = 180.0   # cm
WIDTH = 70.0     # cm

WIDTH_RATIO = 0.75
HEIGHT_RATIO = 0.85

CALIBRATION_FILE = "camera_calibration.xml"

# ==============================
# Load camera calibration
# ==============================

fs = cv2.FileStorage(
    CALIBRATION_FILE,
    cv2.FILE_STORAGE_READ
)

if not fs.isOpened():
    raise RuntimeError("Cannot open calibration XML")

intrinsic = fs.getNode("intrinsic").mat()
distortion = fs.getNode("distortion").mat()

IMAGE_WIDTH = int(fs.getNode("image_width").real())
IMAGE_HEIGHT = int(fs.getNode("image_height").real())

fs.release()

if intrinsic is None or distortion is None:
    raise RuntimeError("Invalid calibration XML")

FX = intrinsic[0, 0]
FY = intrinsic[1, 1]
CX = intrinsic[0, 2]
CY = intrinsic[1, 2]

# ==============================
# Define 3D object points (cm)
# ==============================

objp = np.array([
    [-WIDTH / 2, -HEIGHT / 2, 0],
    [ WIDTH / 2, -HEIGHT / 2, 0],
    [ WIDTH / 2,  HEIGHT / 2, 0],
    [-WIDTH / 2,  HEIGHT / 2, 0]
], dtype=np.float64)

# ==============================
# Initialize HOG + SVM
# ==============================

hog = cv2.HOGDescriptor()
hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)

# ==============================
# Open webcam
# ==============================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

while True:
    start = time.perf_counter()

    ret, src = cap.read()

    if not ret:
        break

    frame_h, frame_w = src.shape[:2]

    if (frame_w, frame_h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        print("Camera resolution does not match calibration")
        break

    # ==============================
    # Detect people
    # ==============================

    rects, weights = hog.detectMultiScale(
        src,
        winStride=(8, 8),
        padding=(32, 32),
        scale=1.05,
        useMeanshiftGrouping=False
    )

    for (x, y, w, h), weight in zip(rects, weights):

        # ==============================
        # Correct bounding box
        # ==============================

        actual_w = w * WIDTH_RATIO
        actual_h = h * HEIGHT_RATIO

        cx = x + w / 2
        cy = y + h / 2

        x1 = cx - actual_w / 2
        y1 = cy - actual_h / 2
        x2 = cx + actual_w / 2
        y2 = cy + actual_h / 2

        # 2D image points
        imgPoints = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float64)

        # ==============================
        # Method 1: Pixel Size
        # ==============================

        height_points = np.array([
            [cx, y1],
            [cx, y2]
        ], dtype=np.float64)

        width_points = np.array([
            [x1, cy],
            [x2, cy]
        ], dtype=np.float64)

        # Correct lens distortion
        height_points = cv2.undistortPoints(
            height_points.reshape(-1, 1, 2),
            intrinsic,
            distortion,
            P=intrinsic
        ).reshape(-1, 2)


        pixel_height = abs(
            height_points[1, 1] - height_points[0, 1]
        )

        if pixel_height <= 0:
            continue

        # Calculate depth using height and width
        distance_height = FY * HEIGHT / pixel_height
        # ==============================
        # Method 2: SolvePnP
        # ==============================

        retval, rvec, tvec = cv2.solvePnP(
            objp,
            imgPoints,
            intrinsic,
            distortion,
            flags=cv2.SOLVEPNP_IPPE
        )

        # ==============================
        # Draw bounding boxes
        # ==============================

        # Original bounding box (green)
        cv2.rectangle(
            src,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Corrected bounding box (yellow)
        cv2.rectangle(
            src,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 255),
            2
        )

        # ==============================
        # Prepare result labels
        # ==============================

        labels = [
            f"Person: {float(weight):.2f}",
            f"Pixel H Z: {distance_height:.1f} cm",
        ]

        if retval and np.isfinite(tvec).all():

            tx, ty, tz = tvec.flatten()

            if tz > 0:

                distance_pnp = np.linalg.norm(tvec)

                labels.extend([
                    f"PnP Z: {tz:.1f} cm",
                    f"PnP Dist: {distance_pnp:.1f} cm",
                ])

        # ==============================
        # Display results
        # ==============================

        text_x = max(0, x)
        text_y = max(55, y - len(labels) * 20)

        for i, label in enumerate(labels):

            cv2.putText(
                src,
                label,
                (text_x, text_y + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

    # ==============================
    # Calculate FPS
    # ==============================

    fps = 1 / (time.perf_counter() - start)

    cv2.putText(
        src,
        f"FPS: {fps:.1f} | People: {len(rects)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("HOG People Distance Estimation", src)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
