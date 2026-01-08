import cv2, numpy as np
from .config import CAMERA_INDEX, USE_MODEL, MODEL_PATH

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if USE_MODEL:
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    labels = ["mask", "no_mask", "shield"]  # match your dataset folder names
else:
    model = None
    labels = []

def predict_face(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    idx = np.argmax(preds)
    return labels[idx], preds[0][idx]

def detect_and_classify(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        label, conf = predict_face(face_img)
        color = (0, 255, 0) if label == "mask" else ((0, 180, 255) if label == "shield" else (0, 0, 255))
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{label} {conf*100:.1f}%", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame

def predict_face_from_frame(frame):
    """
    Detect largest face in frame and run prediction on it.
    Returns (label, confidence)
    """
    if not hasattr(predict_face_from_frame, "face_cascade"):
        predict_face_from_frame.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = predict_face_from_frame.face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        return None, 0.0

    # largest face
    x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    face_img = frame[y:y+h, x:x+w]
    return predict_face(face_img)  # your existing function