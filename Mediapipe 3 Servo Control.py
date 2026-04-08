import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles
import numpy as np
import serial
import time

# serial port to Arduino
ser = None
SERIAL_PORT = "COM6"  # update to the correct COM port for your Arduino
SERIAL_BAUD = 9600
try:
    ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
    time.sleep(2)
    print(f"Serial connected on {SERIAL_PORT} at {SERIAL_BAUD}")
except Exception as e:
    ser = None
    print(f"Could not open {SERIAL_PORT} (check COM port & Arduino reset):", e)

# make sure task model files are present (download if missing)
MODEL_DIR = os.path.dirname(__file__)
pose_model = os.path.join(MODEL_DIR, "pose_landmarker.task")
hand_model = os.path.join(MODEL_DIR, "hand_landmarker.task")

if not os.path.exists(pose_model):
    print("downloading pose landmarker model... this may take a while")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        pose_model,
    )
if not os.path.exists(hand_model):
    print("downloading hand landmarker model...")
    try:
        # generic hand_landmarker bundle (always available)
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            hand_model,
        )
    except Exception as e:
        print("failed to download hand model:", e)
        print("please download manually from https://developers.google.com/mediapipe/solutions/vision/hand_landmarker#models and place it next to this script")
        raise

# task helpers
BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

pose_options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=pose_model),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
pose_detector = PoseLandmarker.create_from_options(pose_options)

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_model),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_detector = HandLandmarker.create_from_options(hand_options)

cap = cv2.VideoCapture(0)

def calculate_angle(a,b,c):
    a=np.array(a)
    b=np.array(b)
    c=np.array(c)

    radians=np.arctan2(c[1]-b[1],c[0]-b[0]) - np.arctan2(a[1]-b[1],a[0]-b[0])
    angle=np.abs(radians*180.0/np.pi)

    if angle>180:
        angle=360-angle

    return angle


def send_to_arduino(angle1, angle2, gesture_code, right_hand_depth=None, depth_diff=None, depth_angle_deg=None, motion_angle_deg=None):
    if ser is None:
        return

    # send motion angle instead of depth angle in the extra fields
    if right_hand_depth is not None and depth_diff is not None and motion_angle_deg is not None:
        payload = f"{angle1},{angle2},{gesture_code},{right_hand_depth:.4f},{depth_diff:.4f},{motion_angle_deg:.1f}\n"
    else:
        payload = f"{angle1},{angle2},{gesture_code}\n"

    try:
        ser.write(payload.encode())
        print("Serial send:", payload.strip())
    except Exception as e:
        print("Serial write failed:", e)


# keep previous values so we don't spam serial
last_angle1 = 0
last_angle2 = 0
last_gesture = -1
last_depth = None
last_depth_angle = None

# reference hand coordinate to measure motion from original point
hand_reference_point = None  # (x,y,z) in normalized camera coordinates

# helper to classify simple right-hand gesture given a list of landmarks

def classify_right_hand_landmarks(landmarks):
    """Return 0 for fist/closed, 1 for open palm, -1 if no landmarks"""
    if landmarks is None:
        return -1
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    extended = []
    for tip, pip in zip(tips, pips):
        extended.append(landmarks[tip].y < landmarks[pip].y)
    return 1 if sum(extended[1:]) >= 3 else 0

# use a simple timestamp counter (ms) for video mode
timestamp = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_result = pose_detector.detect_for_video(mp_image, timestamp)
    hand_result = hand_detector.detect_for_video(mp_image, timestamp)
    timestamp += 33  # roughly 30fps

    # compute gesture code for right hand only
    gesture_code = -1
    right_hand_wrist = None
    right_hand_depth = None
    depth_diff = 0.0
    depth_angle_deg = 0.0
    depth_direction = 'N/A'
    motion_angle_deg = 0.0

    if hand_result and hand_result.hand_landmarks:
        for idx, handedness in enumerate(hand_result.handedness):
            # handedness is a list of Classification objects
            if handedness[0].category_name.lower() == "right":
                landmarks = hand_result.hand_landmarks[idx]
                gesture_code = classify_right_hand_landmarks(landmarks)

                # Use wrist landmark (index 0) for depth and reference
                wrist_lm = landmarks[0]
                right_hand_wrist = (wrist_lm.x, wrist_lm.y, wrist_lm.z)
                right_hand_depth = -wrist_lm.z  # negative z = closer in mediapipe normalized coords

                # set the original reference point once when first detected
                if hand_reference_point is None:
                    hand_reference_point = right_hand_wrist

                dx = right_hand_wrist[0] - hand_reference_point[0]
                dy = right_hand_wrist[1] - hand_reference_point[1]
                dz = right_hand_wrist[2] - hand_reference_point[2]
                depth_diff = -(dz)  # negative dz means moved forward toward camera
                horiz_distance = np.sqrt(dx * dx + dy * dy)
                if horiz_distance > 0.01:  # avoid division by near-zero
                    depth_angle_deg = float(np.degrees(np.arctan2(dz, horiz_distance)))
                else:
                    depth_angle_deg = 0.0  # neutral if no horizontal movement
                motion_angle_deg = float(np.degrees(np.arctan2(dy, dx)))
                depth_direction = "forward" if depth_diff > 0 else "backward" if depth_diff < 0 else "steady"

                # draw the right-hand landmarks
                drawing_utils.draw_landmarks(
                    frame,
                    landmarks,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    drawing_utils.DrawingSpec(color=(0,255,255), thickness=2),
                    drawing_utils.DrawingSpec(color=(0,255,0), thickness=2),
                )
                break

    if pose_result and pose_result.pose_landmarks:
        lm = pose_result.pose_landmarks[0]
        # right side landmarks 12 shoulder,14 elbow,16 wrist,24 hip
        shoulder = [lm[12].x, lm[12].y]
        elbow = [lm[14].x, lm[14].y]
        wrist = [lm[16].x, lm[16].y]
        hip = [lm[24].x, lm[24].y]

        angle2 = calculate_angle(shoulder, elbow, wrist)
        angle1 = calculate_angle(hip, shoulder, elbow)
        angle1 = int(max(0, min(180, angle1)))
        angle2 = int(max(0, min(180, angle2)))

        send_serial = False
        if abs(angle1 - last_angle1) > 2 or abs(angle2 - last_angle2) > 2 or gesture_code != last_gesture:
            send_serial = True

        if right_hand_wrist is not None:
            if last_depth is None or abs(right_hand_depth - last_depth) > 0.01 or abs(depth_angle_deg - (last_depth_angle or 0)) > 1:
                send_serial = True

        if send_serial:
            send_to_arduino(angle1, angle2, gesture_code,
                            right_hand_depth if right_hand_wrist is not None else None,
                            depth_diff if right_hand_wrist is not None else None,
                            None,
                            motion_angle_deg if right_hand_wrist is not None else None)
            last_angle1, last_angle2, last_gesture = angle1, angle2, gesture_code
            last_depth = right_hand_depth
            last_depth_angle = depth_angle_deg

        cv2.putText(frame, f"U:{angle1}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
        cv2.putText(frame, f"F:{angle2}", (30,80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
        if right_hand_wrist is not None:
            cv2.putText(frame, f"Depth:{right_hand_depth:.3f}", (30,110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0),2)
            cv2.putText(frame, f"MotionAngle:{motion_angle_deg:.1f}", (30,140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0),2)
            cv2.putText(frame, f"DepthAngle:{depth_angle_deg:.1f} ({depth_direction})", (30,170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)

        # draw pose landmarks
        for pose_landmarks in pose_result.pose_landmarks:
            # default landmarks style returns a mapping; use it for points
            landmark_style = drawing_styles.get_default_pose_landmarks_style()
            # choose a simple spec for connections (uniform colour/thickness)
            conn_style = drawing_utils.DrawingSpec(color=(0,255,0), thickness=2)
            drawing_utils.draw_landmarks(
                frame,
                pose_landmarks,
                vision.PoseLandmarksConnections.POSE_LANDMARKS,
                landmark_style,
                conn_style,
            )

    # if pose is not available, still send gesture/depth for Arduino to stay responsive
    if not (pose_result and pose_result.pose_landmarks) and right_hand_wrist is not None:
        send_to_arduino(last_angle1, last_angle2, gesture_code,
                        right_hand_depth, depth_diff, None, motion_angle_deg)

    # annotate gesture text
    text = 'None'
    if gesture_code == 1:
        text = 'Open'
    elif gesture_code == 0:
        text = 'Fist'
    cv2.putText(frame, f'Gesture: {text}', (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Tracking", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()