import cv2
from ultralytics import YOLO
import numpy as np
import time

# 🦚 Load custom Peacock Detector model
model = YOLO("peacock_detector_best.pt")

print("📋 Model classes:", model.names)
# Your model has: {0: 'item'} — single class, class 0 is always the peacock

# ✅ Confidence threshold — below = false positive (human), above = real detection
PEACOCK_CONF_THRESHOLD = 0.5

# 🔍 Auto-detect the first available camera
cam_index = -1
backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, 0]

cap = None
for i in range(5):
    for backend in backends:
        try:
            test_cap = cv2.VideoCapture(i, backend) if backend != 0 else cv2.VideoCapture(i)
            if test_cap.isOpened():
                time.sleep(0.5)
                ret, frame = test_cap.read()
                if ret and frame is not None:
                    cam_index = i
                    cap = test_cap
                    print(f"🎥 Using Camera Index: {cam_index}, Backend: {backend}")
                    break
                test_cap.release()
        except Exception as e:
            print(f"⚠️ Backend {backend} failed for index {i}: {e}")
    if cap:
        break

if cam_index == -1 or cap is None:
    print("❌ No camera found! Please check your connection.")
    exit()

# Set resolution
ws, hs = 1280, 720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, ws)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hs)

print(f"✅ Single-class model detected. Tracking class 0 ('{model.names[0]}') with threshold {PEACOCK_CONF_THRESHOLD}")

while True:
    success, img = cap.read()
    if not success or img is None:
        print("⚠️ Failed to grab frame, retrying...")
        time.sleep(0.1)
        continue

    # Use conf=0.1 to let everything through — we apply our own threshold below
    results = model.predict(img, classes=[0], conf=0.1, verbose=False)[0]

    detected = False

    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            if conf >= PEACOCK_CONF_THRESHOLD:
                # ✅ HIGH CONFIDENCE — real peacock
                fx = (x1 + x2) // 2
                fy = (y1 + y2) // 2

                servoX = np.clip(np.interp(fx, [0, ws], [180, 0]), 0, 180)
                servoY = np.clip(np.interp(fy, [0, hs], [180, 0]), 0, 180)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"Peacock {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
                cv2.circle(img, (fx, fy), 80, (0, 0, 255), 2)
                cv2.putText(img, f"({fx}, {fy})", (fx + 15, fy - 15),
                            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
                cv2.line(img, (0, fy), (ws, fy), (0, 0, 0), 2)
                cv2.line(img, (fx, hs), (fx, 0), (0, 0, 0), 2)
                cv2.circle(img, (fx, fy), 15, (0, 0, 255), cv2.FILLED)
                cv2.putText(img, "TARGET LOCKED", (850, 50),
                            cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

                detected = True
                break  # Track the first high-confidence detection only

            else:
                # ❌ LOW CONFIDENCE — false positive (human), show but don't track
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(img, f"False Positive {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)

    if not detected:
        cv2.putText(img, "NO TARGET", (880, 50),
                    cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 3)

    cv2.putText(img, f"Threshold: {PEACOCK_CONF_THRESHOLD}", (10, 30),
                cv2.FONT_HERSHEY_PLAIN, 1.5, (200, 200, 200), 1)

    cv2.imshow("Peacock Tracker - YOLOv8", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()