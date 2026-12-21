import cv2
import os
import numpy as np
from database import connect_db


# Project dataset folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

os.makedirs(DATASET_DIR, exist_ok=True)


# Recognition threshold
THRESHOLD = 50


# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()


# Get student names from database
conn = connect_db()
cursor = conn.cursor()

cursor.execute("SELECT student_id, student_name FROM students")
student_records = cursor.fetchall()

conn.close()

student_names = {
    str(student_id): name for student_id, name in student_records
}


# Prepare training data
faces = []
labels = []
label_to_id = {}

label_number = 0

print("Loading student images...")


# Load student images
for student_id in sorted(os.listdir(DATASET_DIR)):

    student_folder = os.path.join(DATASET_DIR, student_id)

    if not os.path.isdir(student_folder):
        continue

    image_files = os.listdir(student_folder)
    valid_images = 0

    for image_name in image_files:

        image_path = os.path.join(student_folder, image_name)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        faces.append(image)
        labels.append(label_number)

        valid_images += 1

    if valid_images > 0:
        label_to_id[label_number] = student_id
        label_number += 1


# Check training data
if len(faces) == 0:
    print("No student images found!")
    exit()


# Train model
labels = np.array(labels, dtype=np.int32)

recognizer.train(faces, labels)

print("Face recognition model trained!")


# Open webcam
video_cap = cv2.VideoCapture(0)

if not video_cap.isOpened():
    print("Camera could not be opened!")
    exit()


# Real-time face recognition
while True:

    ret, frame = video_cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected_faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in detected_faces:

        # Extract and resize face
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (200, 200))

        # Predict face
        label, confidence = recognizer.predict(face)

        student_id = label_to_id.get(label)

        print(f"Distance: {confidence:.2f}")

        # Check recognition threshold
        if confidence < THRESHOLD and student_id in student_names:

            name = student_names[student_id]

            display_text = f"{name} ({student_id})"
            color = (0, 255, 0)

        else:

            display_text = "Unknown"
            color = (0, 0, 255)

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        # Display student name and USN
        cv2.putText(
            frame,
            display_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        # Display distance score
        cv2.putText(
            frame,
            f"Distance: {confidence:.2f}",
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # Display webcam window
    cv2.imshow("SmartAttend - Face Recognition", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release camera
video_cap.release()
cv2.destroyAllWindows()