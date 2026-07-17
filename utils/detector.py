import cv2

FACE_CASCADE = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

def detect_faces(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    return gray, faces
