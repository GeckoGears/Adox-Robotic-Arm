import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import serial  # for communicating with Arduino
import time

# control how often we send angle updates to Arduino (seconds)
send_interval = 0.5  # adjust as needed to reduce lag/crashes
# only send when angles change by at least this many degrees
angle_threshold = 5  # tolerance to avoid flooding serial with identical values
last_send_time = 0.5
# track last values sent for change detection
last_left_angle = None
last_right_angle = None

# Try to import the solutions pose module for connections and drawing utilities
try:
    import mediapipe.solutions.pose as mp_pose
    import mediapipe.solutions.drawing_utils as mp_drawing
    POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS
except Exception:
    mp_pose = None
    mp_drawing = None
    # Fallback set of connections (common BlazePose topology)
    POSE_CONNECTIONS = [
        (0,1),(0,2),(1,3),(2,4),(0,5),(0,6),(5,7),(7,9),(6,8),(8,10),
        (5,6),(11,12),(11,13),(13,15),(12,14),(14,16),(15,17),(16,18),
        (17,19),(18,20),(19,21),(20,22)
    ]
import urllib.request
import os

def calculate_angle(a, b, c):
    a = np.array(a)  # shoulder
    b = np.array(b)  # elbow
    c = np.array(c)  # wrist

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(cosine_angle))

    return int(angle)

# Model path and URL
model_path = 'pose_landmarker_lite.task'
model_url = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'

# Download model if not present
if not os.path.exists(model_path):
    print("Downloading pose landmarker model...")
    urllib.request.urlretrieve(model_url, model_path)
    print("Model downloaded.")

# list available serial ports for debugging
try:
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    print("Available serial ports:")
    for p in ports:
        print(" ", p.device, p.description)
except Exception:
    pass

# initialize serial connection to Arduino on COM6
try:
    ser = serial.Serial('COM6', 9600, timeout=1)
    time.sleep(2)  # wait for Arduino reset if necessary
    print(f"Opened serial port {ser.port} at {ser.baudrate} baud")
except serial.SerialException as exc:
    print("Failed to open serial port COM6:", exc)
    ser = None

# Create pose landmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(base_options=base_options)
with vision.PoseLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frame_count = 0
    while True:
        ret, frame = cap.read()
        frame_count += 1
        if not ret:
            break
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Create MediaPipe image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        # Detect pose
        if frame_count % 2 == 0:          # only process every other frame
            result = landmarker.detect(mp_image)
        else:
            result = None
        # Draw landmarks and connections
        # result may be None if we skipped processing this frame, or it may
        # lack landmarks when none were detected.  Guard accordingly.
        if result and result.pose_landmarks:
            for pose_landmarks in result.pose_landmarks:  # Assuming one person; adjust if multiple
                # compute pixel coordinates directly for angle calculations
                frame_height, frame_width = frame.shape[:2]
                l_shoulder = (pose_landmarks[11].x * frame_width, pose_landmarks[11].y * frame_height)
                l_elbow    = (pose_landmarks[13].x * frame_width, pose_landmarks[13].y * frame_height)
                l_wrist    = (pose_landmarks[15].x * frame_width, pose_landmarks[15].y * frame_height)
                r_shoulder = (pose_landmarks[12].x * frame_width, pose_landmarks[12].y * frame_height)
                r_elbow    = (pose_landmarks[14].x * frame_width, pose_landmarks[14].y * frame_height)
                r_wrist    = (pose_landmarks[16].x * frame_width, pose_landmarks[16].y * frame_height)

                # Calculate joint angles
                left_angle  = calculate_angle(l_shoulder, l_elbow, l_wrist)
                right_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

                # send angles to Arduino over serial if available, with throttling
                if ser:
                    now = time.time()
                    send_now = False
                    # check interval
                    if now - last_send_time >= send_interval:
                        send_now = True
                    # check angle change threshold
                    if last_left_angle is not None and last_right_angle is not None:
                        if abs(left_angle - last_left_angle) >= angle_threshold or abs(right_angle - last_right_angle) >= angle_threshold:
                            send_now = True
                    if send_now:
                        try:
                            # format: left,right\n (Arduino can parse accordingly)
                            msg = f"{left_angle},{right_angle}\n"
                            ser.write(msg.encode('utf-8'))
                            ser.flush()
                            last_send_time = now
                            last_left_angle = left_angle
                            last_right_angle = right_angle
                            # log outgoing message for debugging
                            print("Serial ->", msg.strip())
                        except Exception as e:
                            print("Serial write error:", e)
                            ser = None
                
                # (debug prints removed) Draw landmarks
                for landmark in pose_landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                # Draw connections
                connections = POSE_CONNECTIONS
                for connection in connections:
                    start_idx, end_idx = connection
                    start_landmark = pose_landmarks[start_idx]
                    end_landmark = pose_landmarks[end_idx]
                    start_point = (int(start_landmark.x * frame.shape[1]), int(start_landmark.y * frame.shape[0]))
                    end_point = (int(end_landmark.x * frame.shape[1]), int(end_landmark.y * frame.shape[0]))
                    cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
        cv2.imshow('Pose Landmarker', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    # close serial port if it was opened
    if ser:
        try:
            ser.close()
            print("Serial port closed")
        except Exception:
            pass