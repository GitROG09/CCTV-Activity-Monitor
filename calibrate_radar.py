# calibrate_radar.py
import cv2
import numpy as np
import sys
import os

# --- Configuration ---
# Update this to point to the exact video you are testing
VIDEO_PATH = os.path.join("data", "raw", "virat", "VIRAT_S_000200_06_001693_001824.mp4")
# -------------------

points = []

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(img, str(len(points)), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow('Calibration - Click 4 Points', img)
        
        if len(points) == 4:
            print("\n--- Calibration Complete ---")
            print("Copy the array below and paste it into the get_homography_matrix() function in app.py:\n")
            print(f"    src_pts = np.float32({points})")
            print("\nClose the image window to exit.")

cap = cv2.VideoCapture(VIDEO_PATH)
ret, img = cap.read()
if not ret:
    print(f"Error: Could not load video at {VIDEO_PATH}")
    sys.exit(1)

print("Click 4 points on the ground to define a rectangle.")
print("CRITICAL: You MUST click them in this exact order:")
print("1. Top-Left\n2. Top-Right\n3. Bottom-Right\n4. Bottom-Left")

cv2.imshow('Calibration - Click 4 Points', img)
cv2.setMouseCallback('Calibration - Click 4 Points', click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()