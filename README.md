# Real-Time Age and Gender Detection

<p align="center">
  <img src="https://img.shields.io/badge/Python-Backend-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/TensorFlow-Model-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-Training-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=flat-square&logo=react&logoColor=111111" alt="React" />
  <img src="https://img.shields.io/badge/TypeScript-Code-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Vite-Build-646CFF?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
</p>

<p align="center">
  A full-stack machine learning web application that predicts age and gender from a live camera capture or an uploaded image.
</p>

---

## Project Overview

Real-Time Age and Gender Detection is a machine learning project built with a custom-trained TensorFlow model, a FastAPI backend, and a React TypeScript frontend.

The application allows users to test the trained model in two ways:

- Capture an image from a live camera.
- Upload an image from the computer.

The image is sent to the Python backend, where the trained model processes the face image and returns the predicted age, gender, and confidence score.

---

## How It Works

Dataset Images  
↓  
TensorFlow Model Training  
↓  
EfficientNetB0 Transfer Learning  
↓  
Trained Model Saved as `.keras` File  
↓  
FastAPI Backend Loads the Model  
↓  
React Frontend Sends Camera or Uploaded Image  
↓  
Model Predicts Age and Gender  
↓  
Result Displays on Website  

---

## Model Details

Base Model: EfficientNetB0

Framework: TensorFlow / Keras

Training Method: Transfer Learning

Input Size: 224 x 224

Main Tasks:

- Gender Classification
- Age Prediction

Model File:

backend/trained_model/age_gender_model.keras

The model is trained using UTKFace-style dataset images where the filename contains the age and gender labels.

Example dataset filename:

25_0_0_20170116174525125.jpg

Meaning:

25 = Age  
0 = Male  
1 = Female  

---

## Main Features

- Live camera capture
- Upload image prediction
- Custom TensorFlow model training
- Age prediction
- Gender prediction
- Confidence score
- FastAPI prediction API
- Responsive React frontend
- Training accuracy report
- Gender confusion matrix heatmap
- Age error distribution chart

---

## Project Structure

age-gender-ai-web/
│
├── backend/
│   ├── main.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── dataset/
│   ├── trained_model/
│   └── reports/
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   └── main.tsx
│   ├── package.json
│   └── vite.config.ts
│
├── .gitignore
└── README.md

---

## Technologies Used

Frontend:

- React
- TypeScript
- Vite
- CSS
- Browser Camera API

Backend:

- Python
- FastAPI
- TensorFlow
- Keras
- EfficientNetB0
- OpenCV
- NumPy
- scikit-learn
- Matplotlib

---

## Backend Setup

Go to the backend folder:

cd backend

Create a virtual environment:

python -m venv venv

Activate the virtual environment:

venv\Scripts\activate

Install backend dependencies:

pip install -r requirements.txt

---

## Train the Model

Place the dataset images inside:

backend/dataset/

Run training:

python train_model.py

After training, the model will be saved here:

backend/trained_model/age_gender_model.keras

Training reports will be generated here:

backend/reports/

Generated report files:

- training_accuracy.png
- gender_confusion_matrix.png
- age_error_distribution.png

---

## Run Backend

Go to backend folder:

cd backend

Activate virtual environment:

venv\Scripts\activate

Start FastAPI backend:

uvicorn main:app --reload

Backend URL:

http://127.0.0.1:8000

Expected backend response:

{
  "message": "Custom Age Gender Detection Backend is running",
  "model_loaded": true,
  "predict_api": "/predict"
}

---

## Frontend Setup

Go to frontend folder:

cd frontend

Install frontend dependencies:

npm install

Run frontend:

npm run dev

Frontend URL:

http://localhost:5173

---

## API Endpoint

POST /predict

Request type:

multipart/form-data

Request field:

file: image

Example response:

{
  "age": 25,
  "gender": "Male",
  "dominant_gender": "Male",
  "confidence": 91.42
}

---

## Important Notes

Large generated files and folders are not uploaded to GitHub.

Ignored folders:

- backend/dataset/
- backend/trained_model/
- backend/reports/
- backend/venv/
- frontend/node_modules/

You need to train the model locally before running prediction.

---

## GitHub Repository

https://github.com/faizandev1/Real-time-age-gender-detection

---

## Author

Faizan Ahmad

GitHub: faizandev1
