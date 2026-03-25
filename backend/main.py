from flask import Flask, send_from_directory, request, jsonify
import cv2
import numpy as np
import base64
from tensorflow.keras.models import load_model

app = Flask(__name__, static_folder="../frontend", static_url_path="")

# Load trained model
model = load_model("models/mask_model.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

@app.route("/")
def home():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"]

    encoded_data = data.split(",")[1]
    img_data = base64.b64decode(encoded_data)

    np_arr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    results = []

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        face_resized = cv2.resize(face, (224, 224))
        face_resized = face_resized / 255.0
        face_resized = np.reshape(face_resized, (1, 224, 224, 3))

        pred = model.predict(face_resized, verbose=0)[0][0]
        confidence = pred if pred > 0.5 else 1 - pred
        confidence = round(confidence * 100, 2)
        label = "No Mask ❌" if pred > 0.5 else "Mask 😷"
        label = f"{label} ({confidence}%)"
        print("Prediction value:", pred)
        
        results.append({
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "label": label
        })

    return jsonify(results)

if __name__ == "__main__":
    app.run(debug=True)