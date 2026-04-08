import os
import urllib.request
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles
import numpy as np

# ── Import serial LAST to avoid circular import with mediapipe ────────────────
# NOTE: Make sure no file called 'serial.py' exists in this script's folder.
import serial as pyserial   # aliased to avoid any name collision

# ── Serial config ─────────────────────────────────────────────────────────────
ser = None
SERIAL_PORT = "COM6"
SERIAL_BAUD = 9600
SERIAL_MIN_INTERVAL = 0.2   # minimum seconds between serial writes (~5 Hz max)

try:
    ser = pyserial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0)
    time.sleep(2)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    print(f"Serial connected on {SERIAL_PORT} at {SERIAL_BAUD}")
except Exception as e:
    ser = None
    print(f"Could not open {SERIAL_PORT}:", e)

# ── Model download (with verification) ───────────────────────────────────────
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
pose_model = os.path.join(MODEL_DIR, "pose_landmarker.task")
hand_model = os.path.join(MODEL_DIR, "hand_landmarker.task")

MIN_MODEL_SIZE = 1_000_000   # 1 MB — corrupt/partial files are smaller than this

def download_model(url, dest):
    """Download a model file and verify it is not corrupted/partial."""
    print(f"Downloading {os.path.basename(dest)} …")
    tmp = dest + ".tmp"
    try:
        urllib.request.urlretrieve(url, tmp)
        size = os.path.getsize(tmp)
        if size < MIN_MODEL_SIZE:
            os.remove(tmp)
            raise RuntimeError(
                f"Downloaded file is too small ({size} bytes) — likely a network error or wrong URL."
            )
        os.replace(tmp, dest)
        print(f"  ✓ Saved to {dest} ({size:,} bytes)")
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"Failed to download {url}:\n  {e}")

def ensure_model(path, url):
    """Download model if missing or suspiciously small."""
    if os.path.exists(path):
        if os.path.getsize(path) < MIN_MODEL_SIZE:
            print(f"Existing model file looks corrupt — re-downloading …")
            os.remove(path)
        else:
            return   # already good
    download_model(url, path)

ensure_model(
    pose_model,
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
)
ensure_model(
    hand_model,
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
)

# ── MediaPipe setup ───────────────────────────────────────────────────────────
BaseOptions     = python.BaseOptions
PoseLandmarker  = vision.PoseLandmarker
HandLandmarker  = vision.HandLandmarker
RunningMode     = vision.RunningMode

pose_options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=pose_model),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
pose_detector = PoseLandmarker.create_from_options(pose_options)

hand_options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_model),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
hand_detector = HandLandmarker.create_from_options(hand_options)

# ── Camera ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# ── Helpers ───────────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

def classify_right_hand(landmarks):
    if landmarks is None:
        return -1
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    extended = [landmarks[t].y < landmarks[p].y for t, p in zip(tips, pips)]
    return 1 if sum(extended[1:]) >= 3 else 0

# ── State ─────────────────────────────────────────────────────────────────────
last_angle1       = 0
last_angle2       = 0
last_gesture      = -1
last_depth        = None
last_servo_depth  = None
hand_reference    = None
shoulder_reference_x = None
last_serial_time  = 0.0
timestamp         = 0          # mediapipe video timestamp (ms)
frame_count       = 0          # for frame skipping

# Thresholds — raise these to send less often
ANGLE_THRESHOLD     = 5        # degrees
DEPTH_THRESHOLD     = 0.03     # normalized units
SERVO_DEPTH_THRESHOLD = 5      # degrees
SHOULDER_SHIFT_MAX = 0.15      # normalized units (x-axis shift from initial position)

# ── Serial send (rate-limited) ────────────────────────────────────────────────
def send_to_arduino(angle1, angle2, gesture_code,
                    right_hand_depth=None, depth_diff=None,
                    servo_depth=None):
    global last_serial_time
    if ser is None or not ser.is_open:
        return

    now = time.monotonic()
    if now - last_serial_time < SERIAL_MIN_INTERVAL:
        return   # too soon — drop this packet

    if servo_depth is not None:
        rh_depth = right_hand_depth if right_hand_depth is not None else 0.0
        dd = depth_diff if depth_diff is not None else 0.0
        payload = f"{angle1},{angle2},{gesture_code},{rh_depth:.3f},{dd:.3f},{servo_depth}\n"
    elif right_hand_depth is not None and depth_diff is not None:
        payload = f"{angle1},{angle2},{gesture_code},{right_hand_depth:.3f},{depth_diff:.3f},0\n"
    else:
        payload = f"{angle1},{angle2},{gesture_code}\n"

    try:
        ser.write(payload.encode())
        # ser.flush()   ensure data is sent
        last_serial_time = now
        print("Serial →", payload.strip())
    except Exception as e:
        print("Serial write failed:", e)

# ── Main loop ─────────────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:  # Process every other frame to reduce load
        cv2.imshow("Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    if frame.shape[:2] != (480, 640):
        frame = cv2.resize(frame, (640, 480))

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    try:
        pose_result = pose_detector.detect_for_video(mp_image, timestamp)
        hand_result = hand_detector.detect_for_video(mp_image, timestamp)
    except Exception as e:
        print(f"Detection error: {e}")
        pose_result = None
        hand_result = None
    timestamp += 33

    # ── Hand processing ───────────────────────────────────────────────────────
    gesture_code     = -1
    right_hand_wrist = None
    right_hand_depth = None
    depth_diff       = 0.0
    depth_angle_deg  = 0.0
    hand_size        = None
    depth_direction  = 'N/A'

    if hand_result and hand_result.hand_landmarks:
        for idx, handedness in enumerate(hand_result.handedness):
            if handedness[0].category_name.lower() != "right":
                continue

            landmarks        = hand_result.hand_landmarks[idx]
            gesture_code     = classify_right_hand(landmarks)
            wrist_lm         = landmarks[0]
            right_hand_wrist = (wrist_lm.x, wrist_lm.y, wrist_lm.z)
            right_hand_depth = -wrist_lm.z
            hand_size        = np.linalg.norm([landmarks[12].x - landmarks[0].x, landmarks[12].y - landmarks[0].y])

            if hand_reference is None:
                hand_reference = right_hand_wrist

            dx = right_hand_wrist[0] - hand_reference[0]
            dy = right_hand_wrist[1] - hand_reference[1]
            dz = right_hand_wrist[2] - hand_reference[2]
            depth_diff       = -dz
            horiz_distance   = np.sqrt(dx*dx + dy*dy)
            depth_angle_deg  = float(np.degrees(np.arctan2(dz, horiz_distance))) if horiz_distance > 0.01 else 0.0
            depth_direction  = "forward" if depth_diff > 0 else ("backward" if depth_diff < 0 else "steady")

            drawing_utils.draw_landmarks(
                frame, landmarks,
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                drawing_utils.DrawingSpec(color=(0,255,255), thickness=2),
                drawing_utils.DrawingSpec(color=(0,255,0),   thickness=2),
            )
            break  # only need the first right hand

    # ── Pose processing ───────────────────────────────────────────────────────
    if pose_result and pose_result.pose_landmarks:
        lm       = pose_result.pose_landmarks[0]
        shoulder = [lm[12].x, lm[12].y]
        elbow    = [lm[14].x, lm[14].y]
        wrist    = [lm[16].x, lm[16].y]
        hip      = [lm[24].x, lm[24].y]

        right_shoulder_x = lm[12].x
        if shoulder_reference_x is None:
            shoulder_reference_x = right_shoulder_x

        shoulder_shift_x = right_shoulder_x - shoulder_reference_x
        shoulder_shift_x = np.clip(shoulder_shift_x, -SHOULDER_SHIFT_MAX, SHOULDER_SHIFT_MAX)
        servo_depth = int(np.interp(shoulder_shift_x, [-SHOULDER_SHIFT_MAX, SHOULDER_SHIFT_MAX], [0, 180]))

        angle2 = int(max(0, min(180, calculate_angle(shoulder, elbow, wrist))))
        angle1 = int(max(0, min(180, calculate_angle(hip, shoulder, elbow))))

        depth_ratio = shoulder_shift_x

        angle_changed   = abs(angle1 - last_angle1) > ANGLE_THRESHOLD or \
                          abs(angle2 - last_angle2) > ANGLE_THRESHOLD
        gesture_changed = gesture_code != last_gesture
        depth_changed   = (
            right_hand_wrist is not None and (
                last_depth is None or
                abs(right_hand_depth - last_depth) > DEPTH_THRESHOLD
            )
        )
        servo_changed   = (
            last_servo_depth is None or
            abs(servo_depth - last_servo_depth) > SERVO_DEPTH_THRESHOLD
        )

        if angle_changed or gesture_changed or depth_changed or servo_changed:
            send_to_arduino(
                angle1, angle2, gesture_code,
                right_hand_depth    if right_hand_wrist is not None else None,
                depth_diff          if right_hand_wrist is not None else None,
                servo_depth,
            )
            last_angle1, last_angle2, last_gesture = angle1, angle2, gesture_code
            last_depth       = right_hand_depth
            last_servo_depth = servo_depth

        cv2.putText(frame, f"U:{angle1}",  (30,50),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"F:{angle2}",  (30,80),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"ShoulderShiftX:{depth_ratio:.3f}",                  (30,110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        cv2.putText(frame, f"ServoDepth:{servo_depth}",                            (30,140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        if right_hand_wrist is not None:
            cv2.putText(frame, f"Depth:{right_hand_depth:.3f}",                        (30,170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
            cv2.putText(frame, f"DepthAngle:{depth_angle_deg:.1f} ({depth_direction})", (30,200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        for pose_landmarks in pose_result.pose_landmarks:
            drawing_utils.draw_landmarks(
                frame, pose_landmarks,
                vision.PoseLandmarksConnections.POSE_LANDMARKS,
                drawing_styles.get_default_pose_landmarks_style(),
                drawing_utils.DrawingSpec(color=(0,255,0), thickness=2),
            )

    elif right_hand_wrist is not None:
        send_to_arduino(last_angle1, last_angle2, gesture_code,
                        right_hand_depth, depth_diff, last_servo_depth)

    gesture_text = {1: 'Open', 0: 'Fist'}.get(gesture_code, 'None')
    cv2.putText(frame, f'Gesture: {gesture_text}', (30,230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close() 