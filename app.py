import cv2
import numpy as np

from detector import detect_faces
from emotion_model import model
from camera import start_camera
from utils.preprocess import preprocess
from utils.labels import EMOTIONS

camera = start_camera()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray, faces = detect_faces(frame)

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        processed = preprocess(face)

        prediction = model.predict(processed, verbose=0)

        emotion = EMOTIONS[np.argmax(prediction)]

        cv2.rectangle(frame,
                      (x, y),
                      (x+w, y+h),
                      (0,255,0),
                      2)

        cv2.putText(frame,
                    emotion,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)

    cv2.imshow("Face Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
