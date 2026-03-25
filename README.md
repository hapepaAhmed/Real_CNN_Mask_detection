# 😷 Real-Time Face Mask Detection Using CNN

A real-time deep learning web application that detects whether a person is **wearing a face mask or not** using a **Convolutional Neural Network (CNN)** and webcam input.

---

## 📌 Project Overview

This project uses a trained **CNN model** to classify faces into two categories:

- **With Mask**
- **Without Mask**

The system works in real time by:

1. Accessing the user's webcam
2. Detecting the face from the camera feed
3. Sending the face image to the backend
4. Predicting whether the face is wearing a mask or not
5. Displaying the result on the web interface

---

## 🚀 Features

- Real-time webcam mask detection
- Face detection using OpenCV
- CNN-based mask classification
- Frontend + Backend full-stack project
- Confidence percentage displayed with prediction
- Easy to run locally

---

## 🛠️ Technologies Used

### Backend
- Python
- Flask
- TensorFlow / Keras
- OpenCV
- NumPy

### Frontend
- HTML
- CSS
- JavaScript

### IDE / Tools
- Cursor IDE
- Git / GitHub

---

## 🧠 Model Information

The CNN model was trained on a dataset containing two classes:

- `with_mask`
- `without_mask`

### Training Results
- **Training Accuracy:** ~97%
- **Validation Accuracy:** ~97%

The trained model is saved as:

```bash
backend/models/mask_model.h5
```

---

## 📂 Project Structure

```bash
mask_detection_project/
│
├── backend/
│   ├── models/
│   │   └── mask_model.h5
│   ├── app.py
│   └── realtime.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── training/
│   └── train_mask.py
│
├── dataset/
│   └── mask/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ How to Run the Project

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

---

### 2️⃣ Create and activate virtual environment

#### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

---

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Run the backend server

```bash
cd backend
python app.py
```

---

### 5️⃣ Open the web app

Open your browser and go to:

```bash
http://127.0.0.1:5000
```

---

## 📸 How It Works

### Step 1 — Face Detection
The webcam captures live frames and OpenCV detects faces.

### Step 2 — Preprocessing
The detected face is:
- cropped
- resized to `224x224`
- normalized

### Step 3 — Prediction
The CNN model predicts whether the face is:

- **Mask 😷**
- **No Mask ❌**

### Step 4 — Result Display
The prediction is shown on the frontend with a bounding box and confidence score.

---

## 📈 Future Improvements

Some future enhancements that can be added:

- More stable face detection using DNN instead of Haar Cascade
- Better UI/UX design
- Faster real-time performance
- Deployment on cloud
- Add emotion detection
- Add attendance or security system integration

---

## 👩‍💻 Author

**Habiba Ahmed**

This project was built as a **deep learning + computer vision full-stack project** for learning and practice.

---

## 📜 License

This project is for educational purposes.