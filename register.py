from database import create_tables, add_student
import cv2
import os

# Create dataset folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

os.makedirs(DATASET_DIR, exist_ok=True)

# Student details
student_id = input("Enter Student USN: ").strip().upper()
student_name = input("Enter Student Name: ").strip()

create_tables()

# Create student folder
student_folder = os.path.join(DATASET_DIR, student_id)
os.makedirs(student_folder, exist_ok=True)

# Load face detector
face_cap = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cap.empty():
    print("Face detector not loaded!")
    exit()

# Open webcam
video_cap = cv2.VideoCapture(0)

count = 0

print("Press C to capture face images")
print("Press Q to quit")

while True:
    ret, frame = video_cap.read()

    if not ret:
        print("Camera not working!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cap.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"Images: {count}/10",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Student Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c') and len(faces) == 1 and count < 10:
        x, y, w, h = faces[0]

        face = gray[y:y+h, x:x+w]

        image_path = os.path.join(
            student_folder,
            f"{count}.jpg"
        )

        cv2.imwrite(image_path, face)

        count += 1
        print(f"Image {count} saved!")

    if count == 10:
        print("Registration completed!")
        break

    if key == ord('q'):
        break

video_cap.release()
cv2.destroyAllWindows()

if count == 10:
    add_student(student_id, student_name)

print("Student:", student_name)
print("Student USN:", student_id)
 