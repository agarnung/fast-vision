from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import cv2
import torch
from ultralytics import YOLO
import numpy as np
import time
import uvicorn # Just to be added in requirements.txt

app = FastAPI()

# Rutas estáticas
current_dir = Path(__file__).parent
static_dir = current_dir / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Página principal
@app.get("/")
def get_index():
    return FileResponse(static_dir / "index.html")

# Inicialización del modelo YOLO
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO('yolo11n.pt').to(device)

# Variables globales
video_url = 'https://lon.rtsp.me/EWkoaP0ZhR6wItB9dZ3ELQ/1746889043/hls/67Q26etY.m3u8?ip=77.224.145.50'
cap = None
last_frame = None
last_time = time.time()  
frame_count = 0 

def get_video_capture():
    global cap
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(video_url)
        if not cap.isOpened():
            print("❌ No se pudo abrir la fuente de video")
            cap = None  # Si no se pudo abrir, asignamos None
    return cap

@app.post("/set_url")
async def set_video_url(request: Request):
    global video_url, cap
    data = await request.json()
    new_url = data.get("url", video_url)

    if new_url != video_url:
        video_url = new_url
        if cap:
            cap.release()
            cap = None  # Se reinicializará luego

    return {"message": "URL actualizada", "url": video_url}

@app.post("/detect")
def detect_objects():
    global last_frame, last_time, frame_count

    cap = get_video_capture()
    if cap is None:
        return {"error": "No se pudo inicializar el video. Verifique la URL."}

    ret, frame = cap.read()
    if not ret or frame is None:
        return {"error": "No se pudo leer el frame."}

    # Calcular FPS
    frame_count += 1
    current_time = time.time()
    elapsed_time = current_time - last_time

    if elapsed_time >= 1.0:  # Si ha pasado 1 segundo
        fps = frame_count / elapsed_time
        frame_count = 0
        last_time = current_time
    else:
        fps = frame_count / elapsed_time
    
    results = model(frame, iou=0.4)
    result = results[0]

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_name} {confidence:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Mostrar FPS en la parte superior derecha
        cv2.putText(frame, f"FPS: {fps:.2f}", (frame.shape[1] - 145, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
        detections.append({
            "class": class_name,
            "confidence": confidence,
            "box": [x1, y1, x2, y2]
        })

    last_frame = frame.copy()
    return {"detections": detections}

@app.get("/image")
def get_image():
    global last_frame

    cap = get_video_capture()
    if cap is None or not cap.isOpened():
        # Si la fuente de video no está disponible, devolver una imagen negra
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', placeholder)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    if last_frame is None:
        # Si no hay un frame previo (por cualquier motivo), devolver la imagen negra
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', placeholder)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    _, buffer = cv2.imencode('.jpg', last_frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")
