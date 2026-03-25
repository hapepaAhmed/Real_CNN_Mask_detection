import cv2
import numpy as np
from tensorflow.keras.models import load_model

# =========================
# Load Model
# =========================
model = load_model("models/mask_model.h5")

# =========================
# Load Face Detector
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# =========================
# Start Camera
# =========================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame (faster)
    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=3,
    minSize=(30, 30)
    )
    print("Faces found:", len(faces))
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # =========================
        # Preprocess for model
        # =========================
        face_resized = cv2.resize(face, (224, 224))
        face_resized = face_resized / 255.0
        face_resized = np.reshape(face_resized, (1, 224, 224, 3))

        # =========================
        # Prediction
        # =========================
        pred = model.predict(face_resized)
        
        label = "Mask 😷" if pred[0][0] > 0.5 else "No Mask ❌"
        
        color = (0, 255, 0) if label == "Mask 😷" else (0, 0, 255)

        # =========================
        # Draw
        # =========================
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Mask Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break
print(label)
print(pred) 
cap.release()
cv2.destroyAllWindows()