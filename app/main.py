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
import warnings
import threading
import re
import httpx
from urllib.parse import urljoin, urlparse

# Suprimir warnings de pkg_resources de Meta SAM3 (deprecation warning)
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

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
# Device selection: 'cuda', 'cpu', or 'auto' (default: 'auto')
device_env = os.getenv('DEVICE', 'auto').lower()
if device_env == 'cuda':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        print(f"⚠️  DEVICE=cuda requested but CUDA not available, using CPU")
elif device_env == 'cpu':
    device = 'cpu'
    print(f"ℹ️  Using CPU (forced by DEVICE=cpu)")
else:  # 'auto' or any other value
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"ℹ️  Auto-detected device: {device}")

print(f"✅ Using device: {device}")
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
        import urllib.request
        import gzip
        import shutil
        
        # Set Hugging Face token if provided via environment variable
        hf_token = os.getenv('HF_TOKEN')
        if hf_token:
            os.environ['HF_TOKEN'] = hf_token
            print("🔐 Using Hugging Face token from environment variable")
        else:
            print("⚠️  No HF_TOKEN found in environment. Hugging Face authentication may be required.")
            print("   Set HF_TOKEN in your .env file or export it before running.")
        
        # Build SAM3 model from Meta
        # Try to find BPE file in multiple locations
        sam3_root = os.path.dirname(sam3.__file__)
        possible_bpe_paths = [
            os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz"),
            os.path.join(sam3_root, "..", "assets", "bpe_simple_vocab_16e6.txt.gz"),
            os.path.join(sam3_root, "..", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
            "/app/assets/bpe_simple_vocab_16e6.txt.gz",
        ]
        
        bpe_path = None
        for path in possible_bpe_paths:
            if os.path.exists(path):
                bpe_path = path
                break
        
        # If not found, download it from GitHub
        if bpe_path is None:
            print("📥 BPE file not found, downloading from GitHub...")
            assets_dir = "/app/assets"
            os.makedirs(assets_dir, exist_ok=True)
            bpe_path = os.path.join(assets_dir, "bpe_simple_vocab_16e6.txt.gz")
            bpe_url = "https://raw.githubusercontent.com/facebookresearch/sam3/main/assets/bpe_simple_vocab_16e6.txt.gz"
            try:
                urllib.request.urlretrieve(bpe_url, bpe_path)
                print(f"✅ Downloaded BPE file to {bpe_path}")
            except Exception as e:
                print(f"❌ Failed to download BPE file: {e}")
                raise FileNotFoundError(f"BPE file not found and could not be downloaded. Please ensure the file exists or check your internet connection.")
        
        # Enable TF32 for Ampere GPUs if CUDA is available
        if device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Build the model
        # Note: Meta SAM3 hardcodes "cuda" in position_encoding.py, which causes issues on CPU-only systems
        try:
            print("🔐 Attempting to load Meta SAM3 model...")
            print("ℹ️  Note: Meta SAM3 model requires Hugging Face authentication.")
            print("ℹ️  If you see authentication errors, see README for setup instructions.")
            sam_model_meta = build_sam3_image_model(bpe_path=bpe_path)
            # Move model to the correct device and ensure all parameters are moved
            sam_model_meta = sam_model_meta.to(device)
            # Verify model is on correct device
            next_param_device = next(sam_model_meta.parameters()).device
            print(f"🔍 Model parameters device: {next_param_device}, target device: {device}")
            if next_param_device.type != device:
                print(f"⚠️  Model device mismatch! Moving all parameters to {device}...")
                sam_model_meta = sam_model_meta.to(device)
                next_param_device = next(sam_model_meta.parameters()).device
                print(f"✅ Model now on device: {next_param_device}")
            
            sam_processor = Sam3Processor(sam_model_meta, confidence_threshold=0.5)
            print(f"✅ Meta SAM3 implementation loaded successfully (device: {device})")
        except RuntimeError as e:
            if "CUDA" in str(e) or "NVIDIA" in str(e):
                print(f"⚠️ Meta SAM3 requires CUDA but it's not available (device: {device})")
                print("Meta SAM3 has hardcoded CUDA in some modules. Falling back to Ultralytics...")
                raise  # Re-raise to trigger fallback to Ultralytics
            else:
                raise
        except Exception as e:
            error_str = str(e)
            if "GatedRepoError" in error_str or "401" in error_str or "authentication" in error_str.lower() or "access" in error_str.lower():
                print("❌ Hugging Face Authentication Required!")
                print("=" * 70)
                print("The Meta SAM3 model requires Hugging Face authentication.")
                print("To authenticate:")
                print("1. Get a Hugging Face token: https://huggingface.co/settings/tokens")
                print("2. Request access to the model: https://huggingface.co/facebook/sam3")
                print("3. Set the token as environment variable: export HF_TOKEN=your_token_here")
                print("   Or in Docker: add 'HF_TOKEN=your_token_here' to your .env file")
                print("4. Login via CLI: huggingface-cli login")
                print("=" * 70)
                raise
            else:
                raise
    except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, Exception) as e:
        error_msg = str(e)
        if "CUDA" in error_msg or "NVIDIA" in error_msg:
            print(f"⚠️ Meta SAM3 requires CUDA but it's not available (device: {device})")
            print("Meta SAM3 has hardcoded CUDA dependencies in position_encoding.py. Falling back to Ultralytics...")
        elif "GatedRepoError" in error_msg or "401" in error_msg or "authentication" in error_msg.lower() or ("access" in error_msg.lower() and "restricted" in error_msg.lower()):
            print("❌ Hugging Face Authentication Required!")
            print("=" * 70)
            print("The Meta SAM3 model requires Hugging Face authentication.")
            print("To authenticate:")
            print("1. Get a Hugging Face token: https://huggingface.co/settings/tokens")
            print("2. Request access to the model: https://huggingface.co/facebook/sam3")
            print("3. Set the token as environment variable: export HF_TOKEN=your_token_here")
            print("   Or in Docker: add 'HF_TOKEN=your_token_here' to your .env file")
            print("4. Login via CLI: huggingface-cli login")
            print("=" * 70)
            print("Falling back to Ultralytics SAM3 implementation...")
        else:
            print(f"❌ Meta SAM3 not available: {e}")
            if "No module named" in error_msg:
                print("Install with: pip install 'git+https://github.com/facebookresearch/sam3.git'")
            elif "BPE file" in error_msg or "No such file" in error_msg:
                print("BPE vocabulary file is required for Meta SAM3. Falling back to Ultralytics...")
        sam_implementation = 'ultralytics'  # Fallback to ultralytics
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
            model_path = str(sam3_model_path) if sam3_model_path.exists() else "sam3.pt"
            sam_overrides = dict(
                conf=0.25,
                task="segment",
                mode="predict",
                model=model_path,
                half=True if device == 'cuda' else False,
                verbose=False
            )
            sam_predictor = SAM3SemanticPredictor(overrides=sam_overrides)
            print(f"⚠️ Falling back to Ultralytics SAM3 implementation (model: {model_path})")
        except (ImportError, AttributeError) as e2:
            print(f"❌ Ultralytics SAM3 also not available: {e2}")
            print("⚠️ SAM functionality will be disabled. Update ultralytics: pip install -U ultralytics>=8.3.237")
            sam_implementation = None
else:
    print(f"⚠️ Unknown SAM_IMPLEMENTATION: {sam_implementation}, using ultralytics")
    try:
        from ultralytics.models.sam import SAM3SemanticPredictor
        model_path = str(sam3_model_path) if sam3_model_path.exists() else "sam3.pt"
        sam_overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            model=model_path,
            half=True if device == 'cuda' else False,
            verbose=False
        )
        sam_predictor = SAM3SemanticPredictor(overrides=sam_overrides)
    except (ImportError, AttributeError) as e:
        print(f"❌ Ultralytics SAM3 not available: {e}")
        print("⚠️ SAM functionality will be disabled. Update ultralytics: pip install -U ultralytics>=8.3.237")
        sam_implementation = None

# Variables globales
video_url = 'https://lon.rtsp.me/EWkoaP0ZhR6wItB9dZ3ELQ/1746889043/hls/67Q26etY.m3u8?ip=77.224.145.50'
cap = None
last_frame = None
last_time = time.time()  
frame_count = 0
current_model_type = 'yolo' # 'yolo' or 'sam'

# Lock para sincronizar acceso a VideoCapture (OpenCV no es thread-safe)
cap_lock = threading.Lock()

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
    with cap_lock:
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(video_url)
            if not cap.isOpened():
                print("❌ No se pudo abrir la fuente de video")
                cap = None # Si no se pudo abrir, asignamos None
    return cap

async def extract_m3u8_url(page_url: str) -> str:
    """
    Extract .m3u8 URL from rtsp.me or similar streaming pages.
    Returns the .m3u8 URL if found, otherwise returns the original URL.
    """
    try:
        # Check if it's already an .m3u8 URL
        if page_url.endswith('.m3u8') or '.m3u8' in page_url:
            return page_url
        
        # Check if it's a rtsp.me URL or similar streaming page
        if 'rtsp.me' not in page_url.lower() and 'rtsp' not in page_url.lower():
            # Not a streaming page, return as-is
            return page_url
        
        print(f"🔍 Extracting .m3u8 URL from: {page_url}")
        
        # Fetch the page content
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(page_url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            response.raise_for_status()
            html_content = response.text
        
        # Try multiple patterns to find .m3u8 URLs
        patterns = [
            r'https?://[^\s"\'<>]+\.m3u8[^\s"\'<>]*',  # Direct .m3u8 URLs
            r'["\']([^"\']*\.m3u8[^"\']*)["\']',  # .m3u8 in quotes
            r'src=["\']([^"\']*\.m3u8[^"\']*)["\']',  # src attribute with .m3u8
            r'url["\']?\s*[:=]\s*["\']([^"\']*\.m3u8[^"\']*)["\']',  # url: "...m3u8"
            r'file["\']?\s*[:=]\s*["\']([^"\']*\.m3u8[^"\']*)["\']',  # file: "...m3u8"
        ]
        
        found_urls = []
        for pattern in patterns:
            matches = re.findall(pattern, html_content, re.IGNORECASE)
            found_urls.extend(matches)
        
        # Also search in script tags (common place for .m3u8 URLs)
        script_pattern = r'<script[^>]*>(.*?)</script>'
        scripts = re.findall(script_pattern, html_content, re.DOTALL | re.IGNORECASE)
        for script in scripts:
            for pattern in patterns:
                matches = re.findall(pattern, script, re.IGNORECASE)
                found_urls.extend(matches)
        
        if found_urls:
            # Use the first found .m3u8 URL
            m3u8_url = found_urls[0]
            # Make absolute URL if relative
            if not m3u8_url.startswith('http'):
                m3u8_url = urljoin(page_url, m3u8_url)
            print(f"✅ Found .m3u8 URL: {m3u8_url}")
            return m3u8_url
        else:
            print(f"⚠️ No .m3u8 URL found in page, using original URL")
            return page_url
            
    except Exception as e:
        print(f"⚠️ Error extracting .m3u8 URL: {e}, using original URL")
        return page_url

@app.post("/set_url")
async def set_video_url(request: Request):
    global video_url, cap
    data = await request.json()
    input_url = data.get("url", video_url)
    
    # Try to extract .m3u8 URL if it's a streaming page
    new_url = await extract_m3u8_url(input_url)

    if new_url != video_url:
        video_url = new_url
        with cap_lock:
            if cap:
                cap.release()
                cap = None # Se reinicializará luego

    return {
        "message": "URL updated", 
        "url": video_url,
        "original_url": input_url,
        "extracted": new_url != input_url
    }

@app.post("/set_model")
async def set_model(request: Request):
    """Switch between YOLO and SAM v3 models"""
    global current_model_type, last_frame
    data = await request.json()
    model_type = data.get("model", "yolo").lower()
    
    if model_type not in ['yolo', 'sam']:
        return {"error": "Invalid model type. Use 'yolo' or 'sam'"}
    
    old_model = current_model_type
    current_model_type = model_type
    
    # Clear last_frame when switching models to avoid showing old detections
    if old_model != current_model_type:
        last_frame = None
        print(f"🔄 Model switched from {old_model.upper()} to {current_model_type.upper()}")
    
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

    # Use lock to synchronize access to VideoCapture (OpenCV is not thread-safe)
    with cap_lock:
        # For SAM mode, capture the most recent frame by discarding old frames
        # This ensures we're using the latest frame from the video stream
        if current_model_type == 'sam' and prompt:
            print("📹 Capturing latest frame from video stream...")
            # Discard a few frames to get the most recent one
            # This helps ensure we're not using a stale frame
            for _ in range(3):
                cap.read()  # Discard old frames
            
            # Now capture the latest frame
            ret, frame = cap.read()
            if not ret or frame is None:
                # If read fails, try one more time
                ret, frame = cap.read()
        else:
            # For YOLO mode, just read normally
            ret, frame = cap.read()
    
    if not ret or frame is None:
        return {"error": "Could not read frame."}
    
    # Validate frame dimensions
    if frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
        return {"error": "Invalid frame dimensions."}
    
    print(f"✅ Frame captured: shape={frame.shape}, timestamp={time.time()}")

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
        # SAM v3 Segmentation with text prompt
        print(f"🔍 SAM detection requested (prompt: '{prompt}')")
        
        if sam_implementation is None:
            print("❌ SAM implementation not available")
            return {
                "error": "SAM is not available. Please install required dependencies or update ultralytics to >=8.3.237",
                "detections": [],
                "model": current_model_type,
                "fps": round(fps, 2)
            }
        
        if not prompt:
            print("⚠️  No prompt provided for SAM")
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
        
        print(f"✅ Processing SAM segmentation with prompt: '{prompt}' (implementation: {sam_implementation})")
        try:
            if sam_implementation == 'ultralytics':
                # Use Ultralytics SAM3SemanticPredictor
                print("📸 Setting image in Ultralytics SAM predictor...")
                sam_predictor.set_image(frame)
                
                # Query with text prompt(s) - can be single string or list
                text_prompts = [prompt] if isinstance(prompt, str) else prompt
                print(f"🔎 Querying SAM with text prompts: {text_prompts}")
                results = sam_predictor(text=text_prompts)
                print(f"✅ SAM results received: {type(results)}")
                if isinstance(results, list):
                    print(f"📋 Results is a list with {len(results)} items")
                    if len(results) > 0:
                        print(f"📋 First result type: {type(results[0])}")
                        if hasattr(results[0], '__dict__'):
                            print(f"📋 First result attributes: {list(results[0].__dict__.keys())}")
                        if hasattr(results[0], 'masks'):
                            print(f"📋 First result has masks: {results[0].masks is not None}")
                        if hasattr(results[0], 'boxes'):
                            print(f"📋 First result has boxes: {results[0].boxes is not None}")
                elif hasattr(results, '__dict__'):
                    print(f"📋 Results attributes: {list(results.__dict__.keys())}")
            elif sam_implementation == 'meta':
                # Use Meta SAM3 implementation
                from PIL import Image
                
                print("📸 Converting frame to PIL Image...")
                # Convert OpenCV frame to PIL Image
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                
                # Set image in processor
                # Ensure processor uses the correct device context
                print(f"🖼️  Setting image in Meta SAM processor (device: {device})...")
                # Verify model is still on correct device before processing
                model_device = next(sam_model_meta.parameters()).device
                print(f"🔍 Model device before set_image: {model_device}, target: {device}")
                if str(model_device) != device:
                    print(f"⚠️  Device mismatch detected! Model on {model_device}, expected {device}")
                    sam_model_meta = sam_model_meta.to(device)
                    # Recreate processor with model on correct device
                    sam_processor = Sam3Processor(sam_model_meta, confidence_threshold=0.5)
                    model_device = next(sam_model_meta.parameters()).device
                    print(f"✅ Processor recreated with model on {model_device}")
                
                # Ensure we're using the correct device for tensor operations
                # Meta SAM3 processor should handle device automatically based on model location
                sam_inference_state = sam_processor.set_image(pil_image)
                
                # Reset prompts and set text prompt
                print(f"📝 Setting text prompt: '{prompt}'")
                sam_processor.reset_all_prompts(sam_inference_state)
                sam_inference_state = sam_processor.set_text_prompt(
                    state=sam_inference_state, 
                    prompt=prompt
                )
                
                # Process the inference state to get final masks (if method exists)
                if hasattr(sam_processor, 'process_state'):
                    print("🔄 Processing inference state...")
                    try:
                        sam_inference_state = sam_processor.process_state(sam_inference_state)
                        print("✅ Inference state processed")
                    except Exception as proc_error:
                        print(f"⚠️  process_state failed: {proc_error}")
                else:
                    print("ℹ️  process_state method not available, using inference state as-is")
                
                # Get results from inference state
                results = sam_inference_state
                print(f"✅ Meta SAM inference state created: {type(sam_inference_state)}")
                print(f"📋 Inference state keys: {list(sam_inference_state.keys()) if isinstance(sam_inference_state, dict) else 'N/A'}")
            else:
                raise ValueError(f"Unknown SAM implementation: {sam_implementation}")
            
            # Process results based on implementation
            masks = None
            boxes = None
            text_prompts = [prompt] if isinstance(prompt, str) else prompt
            
            if sam_implementation == 'ultralytics':
                # Process Ultralytics results
                # Ultralytics SAM returns a list of Results objects
                if results is not None:
                    print(f"🔍 Processing Ultralytics results: type={type(results)}")
                    
                    # Handle list of results (most common case)
                    if isinstance(results, list) and len(results) > 0:  
                        print(f"📦 Processing {len(results)} result(s), combining all masks and boxes")
                        
                        all_masks = []
                        all_boxes = []
                        
                        # Process ALL results, not just the first one
                        for idx, result in enumerate(results):
                            print(f"📦 Processing result {idx + 1}/{len(results)}: type={type(result)}")
                            
                            # Check for masks
                            if hasattr(result, 'masks') and result.masks is not None:
                                print(f"✅ Found masks in result {idx + 1}")
                                if hasattr(result.masks, 'data'):
                                    result_masks = result.masks.data.cpu().numpy()
                                    print(f"📐 Masks shape from data: {result_masks.shape}")
                                else:
                                    # Try to get masks directly
                                    result_masks = result.masks
                                    if torch.is_tensor(result_masks):
                                        result_masks = result_masks.cpu().numpy()
                                    print(f"📐 Masks shape: {result_masks.shape if hasattr(result_masks, 'shape') else 'N/A'}")
                                
                                # Add masks to the list (handle different shapes)
                                if len(result_masks.shape) == 2:  # Single mask (H, W)
                                    all_masks.append(result_masks)
                                elif len(result_masks.shape) == 3:  # Multiple masks (N, H, W)
                                    for mask in result_masks:
                                        all_masks.append(mask)
                                else:
                                    print(f"⚠️  Unexpected mask shape in result {idx + 1}: {result_masks.shape}")
                            else:
                                print(f"⚠️  No masks found in result {idx + 1}")
                            
                            # Check for boxes
                            if hasattr(result, 'boxes') and result.boxes is not None:
                                print(f"✅ Found boxes in result {idx + 1}")
                                if hasattr(result.boxes, 'xyxy'):
                                    result_boxes = result.boxes.xyxy.cpu().numpy()
                                    print(f"📐 Boxes shape from xyxy: {result_boxes.shape}")
                                elif hasattr(result.boxes, 'data'):
                                    result_boxes = result.boxes.data.cpu().numpy()
                                    print(f"📐 Boxes shape from data: {result_boxes.shape}")
                                else:
                                    result_boxes = result.boxes
                                    if torch.is_tensor(result_boxes):
                                        result_boxes = result_boxes.cpu().numpy()
                                    print(f"📐 Boxes shape: {result_boxes.shape if hasattr(result_boxes, 'shape') else 'N/A'}")
                                
                                # Add boxes to the list
                                if len(result_boxes.shape) == 2:  # Multiple boxes (N, 4)
                                    all_boxes.extend(result_boxes)
                                elif len(result_boxes.shape) == 1:  # Single box (4,)
                                    all_boxes.append(result_boxes)
                                else:
                                    print(f"⚠️  Unexpected box shape in result {idx + 1}: {result_boxes.shape}")
                            else:
                                print(f"⚠️  No boxes found in result {idx + 1}")
                        
                        # Combine all masks into a single array
                        if all_masks:
                            masks = np.array(all_masks)
                            print(f"✅ Combined {len(all_masks)} mask(s) into array: shape={masks.shape}")
                        else:
                            masks = None
                        
                        # Combine all boxes into a single array
                        if all_boxes:
                            boxes = np.array(all_boxes)
                            print(f"✅ Combined {len(all_boxes)} box(es) into array: shape={boxes.shape}")
                        else:
                            boxes = None
                    # Handle single result object (fallback)
                    elif hasattr(results, 'masks') and results.masks is not None:
                        if hasattr(results.masks, 'data'):
                            masks = results.masks.data.cpu().numpy()
                        else:
                            masks = results.masks
                            if torch.is_tensor(masks):
                                masks = masks.cpu().numpy()
                    
                    if hasattr(results, 'boxes') and results.boxes is not None:
                        if hasattr(results.boxes, 'xyxy'):
                            boxes = results.boxes.xyxy.cpu().numpy()
                        elif hasattr(results.boxes, 'data'):
                            boxes = results.boxes.data.cpu().numpy()
                        else:
                            boxes = results.boxes
                            if torch.is_tensor(boxes):
                                boxes = boxes.cpu().numpy()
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
                            print(f"📦 Found masks_data: type={type(masks_data)}, shape={getattr(masks_data, 'shape', 'N/A')}")
                            # Convert to numpy
                            if torch.is_tensor(masks_data):
                                masks = masks_data.cpu().numpy()
                                print(f"✅ Converted tensor to numpy: shape={masks.shape}")
                            elif isinstance(masks_data, np.ndarray):
                                masks = masks_data
                                print(f"✅ Masks already numpy: shape={masks.shape}")
                            else:
                                try:
                                    masks = np.array(masks_data)
                                    print(f"✅ Converted to numpy array: shape={masks.shape}")
                                except Exception as conv_error:
                                    print(f"❌ Error converting masks_data to numpy: {conv_error}")
                                    masks = None
                        else:
                            print("⚠️  No masks_data found in inference_state")
                        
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
            print(f"🎨 Processing results - masks: {masks is not None}, boxes: {boxes is not None}")
            if masks is not None:
                print(f"📐 Masks shape: {masks.shape}, Frame shape: {frame.shape}")
                
                # Handle different mask shapes
                if len(masks.shape) == 2:  # Single mask (H, W)
                    masks = masks[np.newaxis, :, :]  # Add batch dimension
                    print(f"📐 Reshaped masks to: {masks.shape}")
                elif len(masks.shape) == 3:  # Multiple masks (N, H, W)
                    print(f"📐 Masks already in correct format: {masks.shape}")
                else:
                    print(f"⚠️  Unexpected mask shape: {masks.shape}, skipping")
                    masks = None
                
                if masks is not None:
                    for i, mask in enumerate(masks):
                        # Validate mask dimensions
                        if mask.size == 0 or len(mask.shape) < 2:
                            print(f"⚠️  Skipping invalid mask {i}: shape={mask.shape if hasattr(mask, 'shape') else 'unknown'}")
                            continue
                        
                        # Check if mask has valid dimensions
                        if mask.shape[0] == 0 or mask.shape[1] == 0:
                            print(f"⚠️  Skipping mask {i} with zero dimensions: shape={mask.shape}")
                            continue
                        
                        print(f"🔍 Processing mask {i}: shape={mask.shape}, dtype={mask.dtype}, size={mask.size}")
                        
                        # Validate frame dimensions
                        if frame.shape[0] == 0 or frame.shape[1] == 0:
                            print(f"❌ Invalid frame dimensions: {frame.shape}")
                            continue
                        
                        # Resize mask to frame size if needed
                        if mask.shape[:2] != frame.shape[:2]:
                            print(f"📏 Resizing mask from {mask.shape[:2]} to ({frame.shape[0]}, {frame.shape[1]})")
                            try:
                                # Ensure mask is 2D for resize
                                if len(mask.shape) > 2:
                                    mask = mask.squeeze()
                                    if len(mask.shape) != 2:
                                        print(f"⚠️  Cannot resize mask {i}: invalid shape after squeeze: {mask.shape}")
                                        continue
                                
                                mask_resized = cv2.resize(mask.astype(np.float32), 
                                                        (int(frame.shape[1]), int(frame.shape[0])), 
                                                        interpolation=cv2.INTER_NEAREST)
                                mask = mask_resized.astype(bool)
                                print(f"✅ Mask {i} resized successfully to {mask.shape}")
                            except Exception as resize_error:
                                print(f"❌ Error resizing mask {i}: {resize_error}, mask_shape={mask.shape}, frame_shape={frame.shape}")
                                continue
                        else:
                            mask = mask.astype(bool)
                            print(f"✅ Mask {i} already correct size: {mask.shape}")
                        
                        # Create colored mask overlay for this mask
                        color = np.random.randint(0, 255, 3, dtype=np.uint8)
                        frame_copy[mask] = frame_copy[mask] * 0.6 + color * 0.4
                        print(f"🎨 Applied mask {i} with color {color}")
                    
                    # Draw bounding boxes if available
                    if boxes is not None and len(boxes) > 0:
                        for box_idx, box in enumerate(boxes):
                            if len(box) >= 4:
                                x1, y1, x2, y2 = map(int, box[:4])
                                box_color = (0, 255, 0)  # Green for boxes
                                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), box_color, 2)
                                label = f"{prompt} #{box_idx + 1}" if len(boxes) > 1 else prompt
                                cv2.putText(frame_copy, label, (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                                print(f"📦 Drew box {box_idx + 1}: ({x1}, {y1}) to ({x2}, {y2})")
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
                print(f"⚠️  No detections found for prompt: '{prompt}'")
                cv2.putText(frame_copy, f"No '{prompt}' found", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                print(f"✅ Found {len(detections)} detection(s) for prompt: '{prompt}'")
                
        except Exception as e:
            import traceback
            error_msg = f"SAM segmentation failed: {str(e)}"
            print(f"❌ Error: {error_msg}")
            print(traceback.format_exc())
            cv2.putText(frame_copy, error_msg[:50], (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return {
                "error": error_msg,
                "detections": [],
                "model": current_model_type,
                "fps": round(fps, 2)
            }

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
def get_image(request: Request):
    global last_frame
    
    # Check if we want a live frame (new capture) or the last processed frame
    live = request.query_params.get("live", "false").lower() == "true"

    cap = get_video_capture()
    if cap is None or not cap.isOpened():
        # Si la fuente de video no está disponible, devolver una imagen negra
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', placeholder)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    # If live=true, always capture a new frame (for live video streaming)
    # If live=false, return last_frame (which contains processed results if available)
    if live:
        # Capture a new frame for live video - don't update last_frame
        # Use lock to synchronize access to VideoCapture
        with cap_lock:
            ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            print(f"📸 Captured live frame for /image: shape={frame.shape}")
            _, buffer = cv2.imencode('.jpg', frame)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        elif last_frame is not None:
            # Fallback to last_frame if capture fails
            print("⚠️ Live capture failed, using last_frame")
            _, buffer = cv2.imencode('.jpg', last_frame)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        else:
            # No frame available at all
            print("⚠️ No frame available, returning placeholder")
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            _, buffer = cv2.imencode('.jpg', placeholder)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
    else:
        # Return last_frame (which contains processed results with detections)
        if last_frame is not None:
            print(f"📤 Returning last_frame (processed result): shape={last_frame.shape}")
            _, buffer = cv2.imencode('.jpg', last_frame)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        else:
            # If no last_frame, capture a new one
            with cap_lock:
                ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                last_frame = frame.copy()
                _, buffer = cv2.imencode('.jpg', last_frame)
                return Response(content=buffer.tobytes(), media_type="image/jpeg")
            else:
                # Fallback: return placeholder
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                _, buffer = cv2.imencode('.jpg', placeholder)
                return Response(content=buffer.tobytes(), media_type="image/jpeg")
