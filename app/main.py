from fastapi import FastAPI
import cv2
from ultralytics import YOLO

app = FastAPI()
model = YOLO('yolo11n.pt') # Puedes elegir otro modelo según tus necesidades

@app.get("/")
def read_root():
    return {"message": "YOLOv11 FastAPI is running"}

@app.get("/detect")
def detect_objects():
    # Capturar un fotograma de la cámara IP
    cap = cv2.VideoCapture('https://rtsp.me/embed/67Q26etY/')
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return {"error": "No se pudo capturar el fotograma"}

    # Realizar la detección
    results = model(frame)
    detections = results[0].boxes.data.tolist()
    return {"detections": detections}
