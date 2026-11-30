
import cv2
import numpy as np
import time

# ==============================
# Parameters
# ==============================

FACE_WIDTH = 14.0     # cm
FACE_HEIGHT = 18.0    # cm

WIDTH_RATIO = 0.75
HEIGHT_RATIO = 0.95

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

print("Camera intrinsic matrix:")
print(intrinsic)

print("\nDistortion coefficients:")
print(distortion)

print(f"\nFX: {FX:.2f}")
print(f"FY: {FY:.2f}")
print(f"CX: {CX:.2f}")
print(f"CY: {CY:.2f}")
print(f"Resolution: {IMAGE_WIDTH}x{IMAGE_HEIGHT}")

# ==============================
# Initialize face detector
# ==============================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Cannot load face cascade")

# ==============================
# Define 3D object points (cm)
# ==============================

objp = np.array([
    [-FACE_WIDTH / 2, -FACE_HEIGHT / 2, 0],
    [ FACE_WIDTH / 2, -FACE_HEIGHT / 2, 0],
    [ FACE_WIDTH / 2,  FACE_HEIGHT / 2, 0],
    [-FACE_WIDTH / 2,  FACE_HEIGHT / 2, 0]
], dtype=np.float64)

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


    # ==============================
    # Detect faces
    # ==============================

    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    rects = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in rects:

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

        # 2D image points (distorted coordinates)
        imgPoints = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float64)

        # ==============================
        # Method 1: Pixel Size
        # ==============================

        # Left and right face midpoints
        width_points = np.array([
            [x1, cy],
            [x2, cy]
        ], dtype=np.float64)

        # Remove lens distortion
        undistorted = cv2.undistortPoints(
            width_points.reshape(-1, 1, 2),
            intrinsic,
            distortion,
            P=intrinsic
        ).reshape(-1, 2)

        # Corrected horizontal pixel width
        pixel_width = abs(
            undistorted[1, 0] - undistorted[0, 0]
        )

        if pixel_width <= 0:
            continue

        distance_pixel = FX * FACE_WIDTH / pixel_width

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
        # Display Pixel Size result
        # ==============================

        cv2.putText(
            src,
            f"Pixel Z: {distance_pixel:.1f} cm",
            (x, y + h + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

        # ==============================
        # Display SolvePnP result
        # ==============================

        if retval and np.isfinite(tvec).all():

            tx, ty, tz = tvec.flatten()

            if tz > 0:

                distance_pnp = np.linalg.norm(tvec)

                cv2.putText(
                    src,
                    f"PnP Z: {tz:.1f} cm",
                    (x, y + h + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 2
                )

                cv2.putText(
                    src,
                    f"PnP Dist: {distance_pnp:.1f} cm",
                    (x, y + h + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 2
                )

    # ==============================
    # Calculate FPS
    # ==============================

    fps = 1 / (time.perf_counter() - start)

    cv2.putText(
        src,
        f"FPS: {fps:.1f} | Faces: {len(rects)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.imshow("Face Distance Estimation", src)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
