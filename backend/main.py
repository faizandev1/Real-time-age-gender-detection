import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model" / "age_gender_model.keras"

IMAGE_SIZE = 224

app = FastAPI(
    title="Custom Age Gender Detection API",
    description="Backend using custom trained TensorFlow model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def load_model_on_startup() -> None:
    global model

    if not MODEL_PATH.exists():
        print("Model not found.")
        print(f"Expected model path: {MODEL_PATH}")
        print("Train model first with: python train_model.py")
        model = None
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Custom model loaded: {MODEL_PATH}")


@app.get("/")
def home() -> Dict[str, Any]:
    return {
        "message": "Custom Age Gender Detection Backend is running",
        "model_loaded": model is not None,
        "predict_api": "/predict",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backend": "FastAPI",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
    }


def prepare_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read uploaded image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) > 0:
        largest_face = max(faces, key=lambda face: face[2] * face[3])
        x, y, w, h = largest_face

        padding = int(w * 0.18)
        x1 = max(x - padding, 0)
        y1 = max(y - padding, 0)
        x2 = min(x + w + padding, image.shape[1])
        y2 = min(y + h + padding, image.shape[0])

        image = image[y1:y2, x1:x2]

    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    return image


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run: python train_model.py",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    temp_file_path = ""

    try:
        suffix = os.path.splitext(file.filename or "image.jpg")[1] or ".jpg"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file_path = temp_file.name
            image_bytes = await file.read()
            temp_file.write(image_bytes)

        input_image = prepare_image(temp_file_path)

        prediction = model.predict(input_image, verbose=0)

        gender_probability = float(prediction["gender_output"][0][0])
        age_prediction = float(prediction["age_output"][0][0]) * 100.0

        if gender_probability >= 0.5:
            gender = "Female"
            confidence = gender_probability * 100
        else:
            gender = "Male"
            confidence = (1 - gender_probability) * 100

        age_prediction = max(1, min(100, round(age_prediction)))

        return {
            "age": age_prediction,
            "gender": gender,
            "dominant_gender": gender,
            "confidence": round(confidence, 2),
            "raw_gender": {
                "Male": round((1 - gender_probability) * 100, 2),
                "Female": round(gender_probability * 100, 2),
            },
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}",
        )

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)