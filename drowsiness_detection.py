import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import math
import csv
from datetime import datetime

# -------------------- CSV LOG SETUP --------------------
log_file = open("drowsiness_log.csv", mode="w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow([
    "Timestamp", "EAR", "MAR", "HeadAngle", "Score", "State"
])

# -------------------- ALARM --------------------
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# -------------------- MEDIAPIPE --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -------------------- LANDMARKS --------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]

NOSE_TIP = 1
CHIN = 152

# -------------------- FUNCTIONS --------------------
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    return np.linalg.norm(mouth[0] - mouth[1]) / np.linalg.norm(mouth[2] - mouth[3])

def head_angle(nose, chin):
    dy = chin[1] - nose[1]
    dx = chin[0] - nose[0]
    return math.degrees(math.atan2(dy, dx))

# -------------------- THRESHOLDS --------------------
EAR_THRESHOLD = 0.25
EYE_TIME = 2.0

MAR_THRESHOLD = 0.6
YAWN_TIME = 1.5

HEAD_DOWN_ANGLE = 25
HEAD_TIME = 1.5

# -------------------- STATE --------------------
eye_start = None
yawn_start = None
head_start = None
alarm_on = False

# -------------------- CAMERA --------------------
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    drowsy_score = 0
    state = "Normal"
    ear = mar = angle = 0

    if results.multi_face_landmarks:
        for face in results.multi_face_landmarks:
            h, w, _ = frame.shape

            # -------- EYES --------
            left_eye = np.array([[int(face.landmark[i].x*w), int(face.landmark[i].y*h)] for i in LEFT_EYE])
            right_eye = np.array([[int(face.landmark[i].x*w), int(face.landmark[i].y*h)] for i in RIGHT_EYE])
            ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2

            if ear < EAR_THRESHOLD:
                eye_start = eye_start or time.time()
                if time.time() - eye_start >= EYE_TIME:
                    drowsy_score += 2
            else:
                eye_start = None

            # -------- MOUTH --------
            mouth = np.array([[int(face.landmark[i].x*w), int(face.landmark[i].y*h)] for i in MOUTH])
            mar = mouth_aspect_ratio(mouth)

            if mar > MAR_THRESHOLD:
                yawn_start = yawn_start or time.time()
                if time.time() - yawn_start >= YAWN_TIME:
                    drowsy_score += 1
            else:
                yawn_start = None

            # -------- HEAD --------
            nose = [int(face.landmark[NOSE_TIP].x*w), int(face.landmark[NOSE_TIP].y*h)]
            chin = [int(face.landmark[CHIN].x*w), int(face.landmark[CHIN].y*h)]
            angle = head_angle(nose, chin)

            if angle > HEAD_DOWN_ANGLE:
                head_start = head_start or time.time()
                if time.time() - head_start >= HEAD_TIME:
                    drowsy_score += 1
            else:
                head_start = None

            # -------- STATE DECISION --------
            if drowsy_score >= 3:
                state = "Critical"
                cv2.putText(frame, "CRITICAL ALERT!", (40, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                if not alarm_on:
                    pygame.mixer.music.play(-1)
                    alarm_on = True
            elif drowsy_score == 2:
                state = "Warning"
                cv2.putText(frame, "WARNING!", (40, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False
            else:
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False

            # -------- DISPLAY --------
            cv2.putText(frame, f"Score: {drowsy_score}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # -------- LOG DATA --------
            log_writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                round(ear, 3),
                round(mar, 3),
                round(angle, 2),
                drowsy_score,
                state
            ])

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
log_file.close()
