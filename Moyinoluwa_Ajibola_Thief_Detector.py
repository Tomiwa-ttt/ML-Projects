"""
Thief Detector - Motion Detection Algorithm
Detects unwanted motion/visitors using background subtraction via webcam feed.
Output: Motion detected (1) or No motion detected (0)
"""

import cv2
import time

# ── 1. Get live video feed from webcam ────────────────────────────────────────
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Give the camera 2 seconds to warm up
print("Camera warming up...")
time.sleep(2)

# ── 2. Read first frame with a retry loop ────────────────────────────────────
reference_frame = None
for attempt in range(30):
    ret, first_frame = cap.read()
    if ret and first_frame is not None:
        gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        reference_frame = cv2.GaussianBlur(gray, (21, 21), 0)
        print(f"Reference background captured on attempt {attempt + 1}.")
        break
    time.sleep(0.1)

if reference_frame is None:
    print("Error: Could not capture reference frame. Check your webcam.")
    cap.release()
    exit()

# ── Set up video writer (avc1/H.264 writes duration metadata correctly) ───────
frame_height, frame_width = first_frame.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'avc1')     # H.264 — correct MP4 duration
out = cv2.VideoWriter('thief_detector_output.mp4', fourcc, 20.0,
                      (frame_width, frame_height))

# Fallback to mp4v if avc1 is not available on this system
if not out.isOpened():
    print("avc1 not available, falling back to mp4v...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('thief_detector_output.mp4', fourcc, 20.0,
                          (frame_width, frame_height))

print("Thief Detector running... Press 'q' to quit.")

# ── Main loop wrapped in try/finally so release() ALWAYS runs ─────────────────
try:
    while True:

        # ── 3. Read current frame & compute Absolute Difference ──────────────
        ret, current_frame = cap.read()
        if not ret or current_frame is None:
            print("Warning: Dropped frame, retrying...")
            time.sleep(0.05)
            continue

        gray_frame = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)

        diff_frame = cv2.absdiff(reference_frame, gray_frame)

        # ── 4. Apply threshold ────────────────────────────────────────────────
        _, thresh_frame = cv2.threshold(diff_frame, 30, 255, cv2.THRESH_BINARY)
        thresh_frame = cv2.dilate(thresh_frame, None, iterations=2)

        # ── 5. Find contours ──────────────────────────────────────────────────
        contours, _ = cv2.findContours(thresh_frame.copy(),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # ── 6. Check contour area, draw rectangle, display UNSAFE if intruder ─
        motion_detected = 0

        for contour in contours:
            if cv2.contourArea(contour) < 5000:
                continue

            motion_detected = 1
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(current_frame, (x, y), (x + w, y + h),
                          (0, 255, 0), 2)

        if motion_detected == 1:
            status_text = "UNSAFE"
            text_color  = (0, 0, 255)        # Red (BGR)
            print("Motion Detected (1) - UNSAFE")
        else:
            status_text = "SAFE"
            text_color  = (0, 255, 0)        # Green (BGR)
            print("No Motion Detected (0) - SAFE")

        # Place status text on the top-right of the frame
        text_size, _ = cv2.getTextSize(status_text,
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        text_x = frame_width - text_size[0] - 20
        cv2.putText(current_frame, status_text, (text_x, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2, cv2.LINE_AA)

        # ── 7. Display frames ─────────────────────────────────────────────────
        cv2.imshow("Thief Detector - Live Feed", current_frame)
        cv2.imshow("Threshold Frame", thresh_frame)
        cv2.imshow("Difference Frame", diff_frame)

        # Write frame to MP4
        out.write(current_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # ── 8. Release all objects (always runs, even on crash/interrupt) ─────────
    cap.release()
    out.release()                            # finalizes MP4 duration metadata
    cv2.destroyAllWindows()
    print("Done. Output saved to 'thief_detector_output.mp4'.")