# Ai-base-attendance-monitoring-system
Ai
pip install opencv-python face-recognition numpy pandas
attendance_system/
│── faces/              # Store known faces here
│   ├── yusuf.jpg
│   ├── ali.jpg
│
│── attendance.csv
│── main.py
import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Load known faces
path = 'faces'
images = []
classNames = []

for file in os.listdir(path):
    img = cv2.imread(f'{path}/{file}')
    images.append(img)
    classNames.append(os.path.splitext(file)[0])

def encode_faces(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

def mark_attendance(name):
    file = 'attendance.csv'
    
    if not os.path.exists(file):
        with open(file, 'w') as f:
            f.write("Name,Time\n")

    df = pd.read_csv(file)

    if name not in df['Name'].values:
        now = datetime.now()
        time = now.strftime('%H:%M:%S')
        with open(file, 'a') as f:
            f.write(f'\n{name},{time}')

print("Encoding faces...")
encodeListKnown = encode_faces(images)
print("Encoding complete")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img_small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    img_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(img_small)
    encodesCurFrame = face_recognition.face_encodings(img_small, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(img, name, (x1,y2+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

            mark_attendance(name)

    cv2.imshow('Attendance System', img)

    if cv2.waitKey(1) == 13:  # Press Enter to exit
        break

cap.release()
cv2.destroyAllWindows()
Name,Time
YUSUF,09:12:05
ALI,09:15:22
