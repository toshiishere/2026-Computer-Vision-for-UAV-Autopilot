
import cv2
import numpy as np

# ========================================
# Configuration
# ========================================

CHESSBOARD_SIZE = (7, 9)
SQUARE_SIZE = 2.0       # cm, change to your actual square size
MIN_IMAGES = 10

OUTPUT_FILE = "camera_calibration.xml"

# ========================================
# Generate 3D object points
# ========================================

objp = np.zeros(
    (CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHESSBOARD_SIZE[0],
    0:CHESSBOARD_SIZE[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

objpoints = []  # 3D points in real-world coordinates
imgpoints = []  # 2D points in image coordinates

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

# ========================================
# Open camera
# ========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

print("SPACE: Capture calibration image")
print("C: Calculate calibration and save XML")
print("Q: Quit")

image_size = None

# ========================================
# Capture calibration images
# ========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    image_size = gray.shape[::-1]

    found, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        None
    )

    if found:

        # Improve corner accuracy to subpixel level
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        cv2.drawChessboardCorners(
            frame,
            CHESSBOARD_SIZE,
            corners,
            found
        )

    # Display status
    cv2.putText(
        frame,
        f"Captured: {len(objpoints)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Board detected" if found else "Board not detected",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if found else (0, 0, 255),
        2
    )

    cv2.imshow("Camera Calibration", frame)

    key = cv2.waitKey(1) & 0xFF

    # SPACE: capture current chessboard
    if key == ord(" "):

        if found:
            objpoints.append(objp.copy())
            imgpoints.append(corners.copy())

            print(f"Captured image {len(objpoints)}")
        else:
            print("Chessboard not detected!")

    # C: perform calibration
    elif key == ord("c"):

        if len(objpoints) < MIN_IMAGES:
            print(f"Capture at least {MIN_IMAGES} images")
            continue

        rms, intrinsic, distortion, rvecs, tvecs = \
            cv2.calibrateCamera(
                objpoints,
                imgpoints,
                image_size,
                None,
                None
            )

        # Extract camera parameters
        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]

        print("\n===== Calibration Result =====")

        print(f"fx = {fx:.4f}")
        print(f"fy = {fy:.4f}")
        print(f"cx = {cx:.4f}")
        print(f"cy = {cy:.4f}")

        print("\nIntrinsic matrix:")
        print(intrinsic)

        print("\nDistortion coefficients:")
        print(distortion)

        print(f"\nRMS reprojection error: {rms:.4f} pixels")

        # ========================================
        # Save results to XML
        # ========================================

        fs = cv2.FileStorage(
            OUTPUT_FILE,
            cv2.FILE_STORAGE_WRITE
        )

        if not fs.isOpened():
            raise RuntimeError("Cannot create XML file")

        fs.write("intrinsic", intrinsic)
        fs.write("distortion", distortion)

        fs.write("fx", float(fx))
        fs.write("fy", float(fy))
        fs.write("cx", float(cx))
        fs.write("cy", float(cy))

        fs.write("image_width", image_size[0])
        fs.write("image_height", image_size[1])

        fs.write("square_size_cm", SQUARE_SIZE)
        fs.write("reprojection_error", float(rms))

        fs.release()

        print(f"\nSaved to {OUTPUT_FILE}")

        break

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
