import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pygame
import os
import sys

# 1. Setup paths

BASE_DIR = r"C:\Users\DELL\OneDrive\Documents\driver drowsiness"

FACE_CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
EYE_CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_eye.xml")
ALARM_PATH = os.path.join(BASE_DIR, "alarm.wav")
EYE_MODEL_PATH = os.path.join(BASE_DIR, "models", "eye_model.h5")
YAWN_MODEL_PATH = os.path.join(BASE_DIR, "models", "yawn_model.h5")


# 2. Verify files exist\

for path, name in [
    (FACE_CASCADE_PATH, "Face Cascade"),
    (EYE_CASCADE_PATH, "Eye Cascade"),
    (ALARM_PATH, "Alarm Sound"),
    (EYE_MODEL_PATH, "Eye Model"),
    (YAWN_MODEL_PATH, "Yawn Model")
]:
    if not os.path.exists(path):
        print(f"ERROR: {name} file not found at:\n{path}")
        sys.exit(1)


# 3. Load cascades

face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)


# 4. Load models

eye_model = load_model(EYE_MODEL_PATH)
yawn_model = load_model(YAWN_MODEL_PATH)


# 5. Initialize Pygame mixer

pygame.init()
try:
    pygame.mixer.init()
    pygame.mixer.music.load(ALARM_PATH)
except pygame.error as e:
    print(f"ERROR: Cannot load alarm sound: {e}")
    sys.exit(1)

# ------------------------------
# 6. Start webcam capture
# ------------------------------
cap = cv2.VideoCapture(0)
eye_score = 0
yawn_score = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read from webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # ---- Eyes Detection ----
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_gray[ey:ey+eh, ex:ex+ew]
            eye_img = cv2.resize(eye_img, (24, 24))
            eye_img = eye_img / 255.0
            eye_img = eye_img.reshape(1, 24, 24, 1)

            pred = eye_model.predict(eye_img, verbose=0)

            if pred < 0.5:
                eye_score += 1
                cv2.putText(frame, "Eyes Closed", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                eye_score = max(eye_score-1, 0)
            break  # only check first detected eye

        # ---- Yawn Detection ----
        mouth = roi_color[int(h*0.6):h, int(w*0.2):int(w*0.8)]
        mouth = cv2.resize(mouth, (64, 64))
        mouth = mouth / 255.0
        mouth = mouth.reshape(1, 64, 64, 3)

        yawn_pred = yawn_model.predict(mouth, verbose=0)
        if yawn_pred > 0.5:
            yawn_score += 1
            cv2.putText(frame, "Yawning", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # ---- Drowsiness Alert ----
    if eye_score > 15 or yawn_score > 15:
        cv2.putText(frame, "DROWSY ALERT!", (100, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play()

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()

from pydub import AudioSegment

# Path to your original alarm file
input_file = r"C:\Users\DELL\OneDrive\Documents\driver drowsiness\alarm.wav"
output_file = r"C:\Users\DELL\OneDrive\Documents\driver drowsiness\alarm.wav"  # overwrite

# Load the audio
sound = AudioSegment.from_file(input_file)

# Export as WAV PCM 16-bit
sound.export(output_file, format="wav", codec="pcm_s16le")

print("Alarm WAV is now PCM 16-bit and ready for Pygame!")
