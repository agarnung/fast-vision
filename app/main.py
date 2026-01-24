from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import cv2
import torch
from ultralytics import YOLO
import numpy as np
import time
import uvicorn
import os

app = FastAPI()

# Configurar path de Ultralytics/YOLO desde variable de entorno
yolo_config_dir = os.getenv('YOLO_CONFIG_DIR', None)
if yolo_config_dir:
    os.environ['YOLO_CONFIG_DIR'] = yolo_config_dir
    # Crear directorio si no existe
    Path(yolo_config_dir).mkdir(parents=True, exist_ok=True)

# Determinar qué implementación de SAM usar
sam_implementation = os.getenv('SAM_IMPLEMENTATION', 'ultralytics').lower()

# Obtener ruta del modelo sam3.pt (en el mismo directorio que main.py, app/)
current_dir = Path(__file__).parent  # app/
sam3_model_path = current_dir / "sam3.pt"  # app/sam3.pt

# Inicialización de modelos (antes de los endpoints para que estén disponibles)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
yolo_model = YOLO('yolo11n.pt').to(device)

# Inicializar SAM según la implementación seleccionada
sam_predictor = None
sam_processor = None
sam_model_meta = None
sam_inference_state = None

if sam_implementation == 'ultralytics':
    from ultralytics.models.sam import SAM3SemanticPredictor
    # Inicializar SAM3SemanticPredictor para segmentación con prompts de texto
    # Usar ruta absoluta al modelo sam3.pt en la raíz del proyecto
    model_path = str(sam3_model_path) if sam3_model_path.exists() else "sam3.pt"
    sam_overrides = dict(
        conf=0.25,
        task="segment",
        mode="predict",
        model=model_path,  # SAM 3 model - busca en la raíz del proyecto
        half=True if device == 'cuda' else False,  # Use FP16 for faster inference on GPU
        verbose=False
    )
    sam_predictor = SAM3SemanticPredictor(overrides=sam_overrides)
    print(f"✅ Using Ultralytics SAM3 implementation (model: {model_path})")
elif sam_implementation == 'meta':
    try:
        import sam3
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from PIL import Image
        
        # Build SAM3 model from Meta
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
        
        # Enable TF32 for Ampere GPUs if CUDA is available
        if device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        sam_model_meta = build_sam3_image_model(bpe_path=bpe_path)
        sam_processor = Sam3Processor(sam_model_meta, confidence_threshold=0.5)
        print("✅ Meta SAM3 implementation loaded successfully")
    except ImportError as e:
        print(f"❌ Meta SAM3 not available: {e}")
        print("Install with: pip install 'git+https://github.com/facebookresearch/sam3.git'")
        sam_implementation = 'ultralytics'  # Fallback to ultralytics
        from ultralytics.models.sam import SAM3SemanticPredictor
        sam_overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            model="sam3.pt",
            half=True if device == 'cuda' else False,
            verbose=False
        )
        sam_predictor = SAM3SemanticPredictor(overrides=sam_overrides)
        print("⚠️ Falling back to Ultralytics SAM3 implementation")
else:
    print(f"⚠️ Unknown SAM_IMPLEMENTATION: {sam_implementation}, using ultralytics")
    from ultralytics.models.sam import SAM3SemanticPredictor
    sam_overrides = dict(
        conf=0.25,
        task="segment",
        mode="predict",
        model="sam3.pt",
        half=True if device == 'cuda' else False,
        verbose=False
    )
    sam_predictor = SAM3SemanticPredictor(overrides=sam_overrides)

# Variables globales
video_url = 'https://lon.rtsp.me/EWkoaP0ZhR6wItB9dZ3ELQ/1746889043/hls/67Q26etY.m3u8?ip=77.224.145.50'
cap = None
last_frame = None
last_time = time.time()  
frame_count = 0
current_model_type = 'yolo' # 'yolo' or 'sam'

# Rutas estáticas
current_dir = Path(__file__).parent
static_dir = current_dir / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Página principal
@app.get("/")
def get_index():
    return FileResponse(static_dir / "index.html")

# Health check endpoint
@app.get("/health")
def health_check():
    """Health check endpoint for monitoring and Docker health checks"""
    return {
        "status": "healthy",
        "service": "Fast Vision API",
        "version": "1.0.0",
        "device": device,
        "model": current_model_type
    } 

def get_video_capture():
    global cap
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(video_url)
        if not cap.isOpened():
            print("❌ No se pudo abrir la fuente de video")
            cap = None # Si no se pudo abrir, asignamos None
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
            cap = None # Se reinicializará luego

    return {"message": "URL updated", "url": video_url}

@app.post("/set_model")
async def set_model(request: Request):
    """Switch between YOLO and SAM v3 models"""
    global current_model_type
    data = await request.json()
    model_type = data.get("model", "yolo").lower()
    
    if model_type not in ['yolo', 'sam']:
        return {"error": "Invalid model type. Use 'yolo' or 'sam'"}
    
    current_model_type = model_type
    return {
        "message": f"Model switched to {model_type.upper()}",
        "model": current_model_type
    }

@app.get("/get_model")
def get_current_model():
    """Get the currently active model type"""
    return {"model": current_model_type}

@app.post("/detect")
async def detect_objects(request: Request):
    global last_frame, last_time, frame_count, current_model_type

    # Get prompt from request if provided (for SAM)
    prompt = None
    try:
        body = await request.json()
        prompt = body.get("prompt", None)
    except:
        pass

    cap = get_video_capture()
    if cap is None:
        return {"error": "Could not initialize video. Please check the URL."}

    ret, frame = cap.read()
    if not ret or frame is None:
        return {"error": "Could not read frame."}

    # Calculate FPS
    frame_count += 1
    current_time = time.time()
    elapsed_time = current_time - last_time

    if elapsed_time >= 1.0:
        fps = frame_count / elapsed_time
        frame_count = 0
        last_time = current_time
    else:
        fps = frame_count / elapsed_time
    
    detections = []
    frame_copy = frame.copy()
    
    if current_model_type == 'yolo':
        # YOLO Object Detection
        results = yolo_model(frame, iou=0.4)
        result = results[0]

        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = yolo_model.names[cls_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(frame_copy, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
            detections.append({
                "class": class_name,
                "confidence": confidence,
                "box": [x1, y1, x2, y2],
                "type": "detection"
            })
    
    elif current_model_type == 'sam':
        # SAM v3 Segmentation with text prompt using SAM3SemanticPredictor
        if not prompt:
            # If no prompt provided, show message on frame
            cv2.putText(frame_copy, "Enter text prompt and click 'Detect'", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            last_frame = frame_copy.copy()
            return {
                "detections": [],
                "model": current_model_type,
                "fps": round(fps, 2),
                "error": "Text prompt is required for SAM segmentation"
            }
        
        try:
            if sam_implementation == 'ultralytics':
                # Use Ultralytics SAM3SemanticPredictor
                sam_predictor.set_image(frame)
                
                # Query with text prompt(s) - can be single string or list
                text_prompts = [prompt] if isinstance(prompt, str) else prompt
                results = sam_predictor(text=text_prompts)
            elif sam_implementation == 'meta':
                # Use Meta SAM3 implementation
                from PIL import Image
                
                # Convert OpenCV frame to PIL Image
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                
                # Set image in processor
                sam_inference_state = sam_processor.set_image(pil_image)
                
                # Reset prompts and set text prompt
                sam_processor.reset_all_prompts(sam_inference_state)
                sam_inference_state = sam_processor.set_text_prompt(
                    state=sam_inference_state, 
                    prompt=prompt
                )
                
                # Get results from inference state
                results = sam_inference_state
            else:
                raise ValueError(f"Unknown SAM implementation: {sam_implementation}")
            
            # Process results based on implementation
            masks = None
            boxes = None
            
            if sam_implementation == 'ultralytics':
                # Process Ultralytics results
                if results is not None:
                    if hasattr(results, 'masks') and results.masks is not None:
                        if hasattr(results.masks, 'data'):
                            masks = results.masks.data.cpu().numpy()
                        else:
                            masks = results.masks
                    
                    if hasattr(results, 'boxes') and results.boxes is not None:
                        if hasattr(results.boxes, 'xyxy'):
                            boxes = results.boxes.xyxy.cpu().numpy()
                        elif hasattr(results.boxes, 'data'):
                            boxes = results.boxes.data.cpu().numpy()
            elif sam_implementation == 'meta':
                # Process Meta SAM3 results from inference_state
                # Meta SAM3 inference_state contains masks and other data
                # We need to extract masks from the state for visualization
                if sam_inference_state is not None:
                    # The inference_state is a dict-like object with masks
                    # Extract masks - they might be in different formats
                    try:
                        # Try to get masks directly
                        if hasattr(sam_inference_state, 'masks'):
                            masks_data = sam_inference_state.masks
                        elif isinstance(sam_inference_state, dict) and 'masks' in sam_inference_state:
                            masks_data = sam_inference_state['masks']
                        else:
                            # Try to get from processor's internal state
                            masks_data = None
                        
                        if masks_data is not None:
                            # Convert to numpy
                            if torch.is_tensor(masks_data):
                                masks = masks_data.cpu().numpy()
                            elif isinstance(masks_data, np.ndarray):
                                masks = masks_data
                            else:
                                masks = np.array(masks_data)
                        
                        # Extract boxes if available
                        if hasattr(sam_inference_state, 'boxes'):
                            boxes_data = sam_inference_state.boxes
                        elif isinstance(sam_inference_state, dict) and 'boxes' in sam_inference_state:
                            boxes_data = sam_inference_state['boxes']
                        else:
                            boxes_data = None
                        
                        if boxes_data is not None:
                            if torch.is_tensor(boxes_data):
                                boxes = boxes_data.cpu().numpy()
                            elif isinstance(boxes_data, np.ndarray):
                                boxes = boxes_data
                            else:
                                boxes = np.array(boxes_data)
                    except Exception as e:
                        print(f"Error extracting Meta SAM3 results: {e}")
                        masks = None
                        boxes = None
            
            # Draw masks and boxes
            if masks is not None:
                
                # Draw masks and boxes
                if masks is not None:
                    # Handle different mask shapes
                    if len(masks.shape) == 2:  # Single mask (H, W)
                        masks = masks[np.newaxis, :, :]  # Add batch dimension
                    elif len(masks.shape) == 3:  # Multiple masks (N, H, W)
                        pass  # Already in correct format
                    
                    for i, mask in enumerate(masks):
                        # Resize mask to frame size if needed
                        if mask.shape[:2] != frame.shape[:2]:
                            mask = cv2.resize(mask.astype(np.float32), 
                                            (frame.shape[1], frame.shape[0]), 
                                            interpolation=cv2.INTER_NEAREST).astype(bool)
                        else:
                            mask = mask.astype(bool)
                        
                        # Create colored mask overlay
                        color = np.random.randint(0, 255, 3, dtype=np.uint8)
                        frame_copy[mask] = frame_copy[mask] * 0.6 + color * 0.4
                        
                        # Draw bounding box if available
                        if boxes is not None and i < len(boxes):
                            if len(boxes[i]) >= 4:
                                x1, y1, x2, y2 = map(int, boxes[i][:4])
                                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color.tolist(), 2)
                                label = f"{text_prompts[0] if len(text_prompts) == 1 else prompt}"
                                cv2.putText(frame_copy, label, (x1, y1 - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color.tolist(), 2)
                                
                                detections.append({
                                    "class": text_prompts[0] if len(text_prompts) == 1 else prompt,
                                    "confidence": 1.0,  # SAM doesn't provide confidence scores
                                    "box": [int(x1), int(y1), int(x2), int(y2)],
                                    "type": "segmentation",
                                    "prompt": prompt
                                })
                        else:
                            # No box, but we have a mask - calculate bounding box from mask
                            coords = np.column_stack(np.where(mask))
                            if len(coords) > 0:
                                y_min, x_min = coords.min(axis=0)
                                y_max, x_max = coords.max(axis=0)
                                cv2.rectangle(frame_copy, (x_min, y_min), (x_max, y_max), color.tolist(), 2)
                                label = f"{text_prompts[0] if len(text_prompts) == 1 else prompt}"
                                cv2.putText(frame_copy, label, (x_min, y_min - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color.tolist(), 2)
                                
                                detections.append({
                                    "class": text_prompts[0] if len(text_prompts) == 1 else prompt,
                                    "confidence": 1.0,
                                    "box": [int(x_min), int(y_min), int(x_max), int(y_max)],
                                    "type": "segmentation",
                                    "prompt": prompt
                                })
            
            if not detections:
                # No objects found
                cv2.putText(frame_copy, f"No '{prompt}' found", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
        except Exception as e:
            import traceback
            error_msg = f"SAM segmentation failed: {str(e)}"
            print(f"Error: {error_msg}")
            print(traceback.format_exc())
            cv2.putText(frame_copy, error_msg[:50], (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return {"error": error_msg}

    # Display FPS and model type
    model_label = f"Model: {current_model_type.upper()}"
    cv2.putText(frame_copy, model_label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame_copy, f"FPS: {fps:.2f}", (frame_copy.shape[1] - 145, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    last_frame = frame_copy.copy()
    return {
        "detections": detections,
        "model": current_model_type,
        "fps": round(fps, 2)
    }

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
