# Fast Vision

A FastAPI-based computer vision application for real-time object detection and image segmentation using YOLO and SAM v3 models.

> ⚠️ Disclaimer 
>
> This project is for educational purposes, focusing on learning FastAPI, backend development, and Software as a Service (SaaS).

## Overview

Fast Vision is a modern web application that provides real-time object detection and segmentation capabilities on live video streams. It leverages state-of-the-art 
deep learning models (YOLO11 and SAM v3) to process video frames and provide visual feedback through an intuitive web interface.

### Key Features

- **Dual Model Support**: Switch between YOLO (object detection) and SAM v3 (segmentation) models on the fly
- **Real-time Processing**: Process live video streams with FPS monitoring
- **Web-based Interface**: Simple, responsive web UI for easy interaction
- **RESTful API**: Well-documented API endpoints for integration
- **Docker Support**: Containerized deployment for easy setup and distribution
- **GPU Acceleration**: Automatic CUDA support when available

"Sam" resuls (ha-ha-ha):

**INSERTAR TABLA HTML CON RESULTADOS DE ASSETS**

## Table of Contents

- [Technologies](#technologies)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Models](#models)
- [Development](#development)
- [References](#references)

## Technologies

### Backend

- **FastAPI**: Modern, fast web framework for building APIs with Python
- **Uvicorn**: ASGI server for running FastAPI applications
- **PyTorch**: Deep learning framework for model inference
- **Ultralytics**: High-level API for YOLO and SAM models
- **OpenCV**: Computer vision library for image processing and video capture
- **NumPy**: Numerical computing library

### Frontend

- **HTML5/CSS3**: Modern web standards
- **Vanilla JavaScript**: No framework dependencies for lightweight performance

### Deployment

- **Docker**: Containerization for consistent environments
- **Docker Compose**: Multi-container orchestration

## Architecture

### System Flow

```
┌─────────────┐     HTTP Request      ┌──────────────┐
│             │ ────────────────────> │              │
│   Client    │                       │   FastAPI    │
│ (Browser)   │ <──────────────────── │   Server     │
│             │     HTTP Response     │              │
└─────────────┘                       └──────┬───────┘
                                             │
                                             v
                                    ┌─────────────────┐
                                    │  Video Capture  │
                                    │    (OpenCV)     │
                                    └────────┬────────┘
                                             │
                                             v
                                    ┌─────────────────┐
                                    │  Frame Capture  │
                                    │   from Stream   │
                                    └────────┬────────┘
                                             │
                                             v
                          ┌──────────────────┴──────────────────┐
                          │                                     │
                          v                                     v
                  ┌──────────────┐                    ┌──────────────┐
                  │   YOLO Model │                    │   SAM v3     │
                  │  (Detection) │                    │ (Segmentation)│
                  └──────┬───────┘                    └──────┬───────┘
                         │                                    │
                         └────────────┬───────────────────────┘
                                      │
                                      v
                            ┌─────────────────┐
                            │  Process Results │
                            │  Draw Annotations│
                            └────────┬─────────┘
                                     │
                                     v
                            ┌─────────────────┐
                            │  Return JSON +  │
                            │  Annotated Image│
                            └─────────────────┘
```

### Request Flow

1. **Client Request**: The browser sends an HTTP POST request to `/detect`
2. **Video Capture**: The server captures a frame from the live video stream using OpenCV
3. **Model Inference**: The selected model (YOLO or SAM v3) processes the frame
4. **Result Processing**: Detections/segmentations are extracted and formatted
5. **Image Annotation**: Results are drawn on the frame (bounding boxes or masks)
6. **Response**: JSON data with detections and annotated image are returned
7. **Display**: The client displays the annotated frame and updates the UI

## Installation

### Prerequisites

- Python 3.12+ (for local development)
- Docker and Docker Compose (for containerized deployment)
- **NVIDIA GPU with Docker GPU support** (optional, for faster inference):
  - Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
  - Verify with: `docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi`
- **SAM 3 model weights** (`sam3.pt`) - See [SAM v3 Model](#sam-v3-segment-anything-model) section for download instructions

### Without Docker

1. **Create a virtual environment**:
   ```bash
   python3 -m venv fast-vision-env
   source fast-vision-env/bin/activate  # On Windows: fast-vision-env\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   cd app
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

   Or with custom host/port:
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8080
   ```

4. **Access the application**:
   - Web UI: `http://localhost:8000`
   - API Docs: `http://localhost:8000/docs`

### With Docker

1. **Configure environment variables** (optional):
   - Copy `.env.example` to `.env`: `cp .env.example .env`
   - Edit `.env` to customize settings:
     ```bash
     PORT=8080
     SAM_IMPLEMENTATION=meta  # or "ultralytics" (default)
     ```

2. **Build and run with Docker Compose**:
   ```bash
   docker-compose up --build
   ```
   
   > **Note**: The Docker image includes both Ultralytics and Meta SAM3 implementations, so you can switch between them using the `SAM_IMPLEMENTATION` environment variable without rebuilding.
   
   > **GPU Support**: If you have an NVIDIA GPU, the `docker-compose.yml` is configured to use it. Make sure you have the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed. Verify GPU access with: `docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi`

   For detached mode (background):
   ```bash
   docker-compose up -d --build
   ```

3. **Access the application**:
   - Web UI: `http://localhost:8000` (or your custom port)
   - API Docs: `http://localhost:8000/docs` (or your custom port)

4. **Stop the application**:
   ```bash
   docker-compose down
   ```

   > **Note**: After the first build, you only need to rebuild (`--build`) when:
   > - Code changes are made
   > - `requirements.txt` is updated
   > - `Dockerfile` is modified
   > 
   > Otherwise, simply run `docker-compose up` or `docker-compose up -d`

### Configuration

The application uses environment variables for configuration. A `.env` file is provided for easy customization:

- **`.env.example`**: Template file with default values
- **`.env`**: Actual configuration file (created from `.env.example`)

**Available variables**:
- `PORT`: Port number for the FastAPI server (default: 8000)
- `PYTHONUNBUFFERED`: Python output buffering (default: 1). Set to 1 to see logs in real-time in Docker, 0 for buffered output.
- `YOLO_CONFIG_DIR`: Directory where Ultralytics/YOLO models and configuration are stored (default: `/app/models` in Docker). This prevents the warning about `/root/.config/Ultralytics` not being writeable and avoids using `/tmp`.
- `SAM_IMPLEMENTATION`: SAM 3 implementation to use - `"ultralytics"` (default) or `"meta"`. Meta implementation requires: `pip install 'git+https://github.com/facebookresearch/sam3.git'`
- `HF_TOKEN`: Hugging Face authentication token (required for Meta SAM3). Get your token from [Hugging Face Settings](https://huggingface.co/settings/tokens) and request access to [facebook/sam3](https://huggingface.co/facebook/sam3). See the [Hugging Face Authentication](#hugging-face-authentication) section below.
- `DEVICE`: Device selection - `"cuda"` (force GPU), `"cpu"` (force CPU), or `"auto"` (auto-detect, default). When set to `"cuda"`, falls back to CPU if CUDA is not available.

To change the configuration, edit the `.env` file:
```bash
PORT=8080
PYTHONUNBUFFERED=1
YOLO_CONFIG_DIR=/app/models
SAM_IMPLEMENTATION=ultralytics  # or "meta"
HF_TOKEN=your_huggingface_token_here  # Required for Meta SAM3
DEVICE=auto  # or "cuda" or "cpu"
```

> [!NOTE]
> 
> **Model Storage**: By default, Ultralytics tries to use `/root/.config/Ultralytics` which may not be writeable in Docker containers, causing it to fall back to `/tmp` or the current working directory. Setting `YOLO_CONFIG_DIR` explicitly controls where models and configuration are stored, which is especially useful in Docker containers to persist models in a volume or specific directory.

Then restart the Docker container:
```bash
docker-compose down
docker-compose up
```

## Usage

### Web Interface

1. **Open the application** in your browser at `http://localhost:8000`

2. **Configure video stream URL** (optional):
   - Enter a new video stream URL in the input field
   - Click "Update URL" to change the stream source
   - Default URL is pre-filled

3. **Select a model**:
   - Choose between **YOLO** (Object Detection) or **SAM v3** (Segmentation)
   - The active model is displayed with a status indicator
   - **For SAM v3**: A text input field will appear where you can enter prompts

4. **Start detection**:
   - **YOLO mode**: Click "Start Detection" to begin continuous real-time detection
   - **SAM v3 mode**: Enter a text prompt (e.g., "person", "car", "face") and click "Detect" to segment objects matching the description
   - The video frame will update with annotations
   - FPS and detection count are displayed in the info panel

5. **Stop detection**:
   - Click "Stop Detection" to halt processing (YOLO mode only)
   - SAM v3 mode performs one-shot detection per prompt

### Finding Video Stream URLs

To use your own video stream, you need an HLS (HTTP Live Streaming) URL. Fast Vision supports **automatic extraction** from streaming pages like rtsp.me, or you can manually find the `.m3u8` URL.

#### Method 1: Automatic Extraction (Recommended)

Fast Vision can automatically extract the `.m3u8` URL from streaming pages like rtsp.me:

1. **Copy the streaming page URL** (e.g., `https://rtsp.me/embed/xxxxx/` or `https://www.webcamsdeasturias.com/...`)
2. **Paste it directly** into the video URL input field in Fast Vision
3. **Click "Update URL"** - Fast Vision will automatically:
   - Detect that it's a streaming page
   - Scrape the page to find the `.m3u8` URL
   - Extract and use the stream URL automatically
4. You'll see a confirmation message showing both the original URL and the extracted `.m3u8` URL

**Example**: If you paste `https://rtsp.me/embed/8NEeNBRH/`, Fast Vision will automatically find and use the corresponding `.m3u8` stream URL.

![marco_extraer_rstp](./assets/marco_extraer_rstp.png)

> [!NOTE]
> 
> Automatic extraction works best with rtsp.me and similar streaming platforms. If automatic extraction fails, use the manual method below.

#### Method 2: Manual Extraction (Fallback)

If automatic extraction doesn't work, you can manually find the `.m3u8` URL:

1. Open the video/webcam page in your browser
2. Press `F12` to open Developer Tools
3. Go to the **Network** tab
4. Filter for `.m3u8` files
5. Copy the stream URL and paste it directly into Fast Vision

![Finding Video Stream URL](assets/url.png)

**Example URLs** (mainly from (**skylinewebcams.com**)[https://www.skylinewebcams.com/] and (**https://rtsp.me/es/**)[https://rtsp.me/es/]):
```
Ejemplos de https://www.webcamsdeasturias.com/:

   https://lon.rtsp.me/e-YxN96polw0snE9up1rlw/1746890270/hls/akBSN4td.m3u8?ip=77.224.145.50
   https://lon.rtsp.me/pL9LzeVBkJY5bWsSNpGP-g/1746890074/hls/67Q26etY.m3u8?ip=77.224.145.50
   https://lon.rtsp.me/8Xcl9xu5XIPDXQzZGjr9AA/1769273094/hls/E99FdkSa.m3u8?ip=95.121.33.147

Ejemplos de https://www.webcamsencantabria.com, https://www.skylinewebcams.com/es/webcam/espana/cantabria/santander/playa-del-sardinero.html:

   https://hd-auth.skylinewebcams.com/live.m3u8?a=fk4cu1iut0v11s446c2l8nt393

Ejemplos de https://www.skylinewebcams.com/es/webcam/espana/asturias/somiedo/la-peral-parque-natural-de-somiedo.html:

   https://hd-auth.skylinewebcams.com/live.m3u8?a=fk4cu1iut0v11s446c2l8nt393
```

## API Documentation

### Endpoints

| Endpoint | Method | Description | Input | Output | Notes |
|----------|--------|-------------|-------|--------|-------|
| `/` | GET | Serve the main web interface | None | HTML page | Home page |
| `/health` | GET | Health check endpoint | None | JSON with status | For monitoring and Docker health checks |
| `/detect` | POST | Perform inference on a video frame | None | JSON with detections | Processes current frame |
| `/image` | GET | Get the last annotated frame | None | JPEG image | Requires `/detect` first |
| `/set_url` | POST | Update video stream URL | `{"url": "string"}` | JSON confirmation | Changes video source |
| `/set_model` | POST | Switch between YOLO and SAM | `{"model": "yolo"\|"sam"}` | JSON confirmation | Model selection |
| `/get_model` | GET | Get current active model | None | JSON with model type | Status check |

### Endpoint Details

#### `GET /health`

Health check endpoint for monitoring and Docker health checks.

**cURL example**:
```bash
curl -X GET http://localhost:8000/health | jq
```

**Response**:
```json
{
  "status": "healthy",
  "service": "Fast Vision API",
  "version": "1.0.0",
  "device": "cpu",
  "model": "yolo"
}
```

#### `POST /detect`

Performs object detection or segmentation on the current video frame.

**cURL example**:
```bash
curl -X POST http://localhost:8000/detect | jq
```

**Response**:
```json
{
  "detections": [
    {
      "class": "person",
      "confidence": 0.95,
      "box": [100, 150, 300, 450],
      "type": "detection"  // or "segmentation"
    }
  ],
  "model": "yolo",  // or "sam"
  "fps": 24.5
}
```

#### `GET /image`

Returns the last processed frame with annotations drawn.

**cURL example**:
```bash
curl -X GET http://localhost:8000/image -o output.jpg
```

**Response**: JPEG image (binary)

#### `POST /set_url`

Updates the video stream URL. Supports both direct `.m3u8` URLs and automatic extraction from streaming pages (e.g., rtsp.me).

**cURL example** (direct `.m3u8` URL):
```bash
curl -X POST http://localhost:8000/set_url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/stream.m3u8"}' | jq
```

**cURL example** (automatic extraction from streaming page):
```bash
curl -X POST http://localhost:8000/set_url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://rtsp.me/embed/xxxxx/"}' | jq
```

**Request**:
```json
{
  "url": "https://example.com/stream.m3u8"
}
```

**Response** (when automatic extraction is used):
```json
{
  "message": "URL updated",
  "url": "https://lon.rtsp.me/.../stream.m3u8",
  "original_url": "https://rtsp.me/embed/xxxxx/",
  "extracted": true
}
```

**Response** (when direct URL is used):
```json
{
  "message": "URL updated",
  "url": "https://example.com/stream.m3u8",
  "original_url": "https://example.com/stream.m3u8",
  "extracted": false
}
```

#### `POST /set_model`

Switches between YOLO and SAM v3 models.

**cURL example**:
```bash
curl -X POST http://localhost:8000/set_model \
  -H "Content-Type: application/json" \
  -d '{"model": "yolo"}' | jq
```

**Request**:
```json
{
  "model": "yolo" // or "sam"
}
```

**Response**:
```json
{
  "message": "Model switched to YOLO",
  "model": "yolo"
}
```

#### `GET /get_model`

Returns the currently active model.

**cURL example**:
```bash
curl -X GET http://localhost:8000/get_model | jq
```

**Response**:
```json
{
  "model": "yolo" // or "sam"
}
```

### Interactive API Documentation

FastAPI automatically generates interactive API documentation using OpenAPI/Swagger:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Models

### YOLO (You Only Look Once)

**Model**: YOLO11n (nano variant)

**Purpose**: Real-time object detection

**Output**: Bounding boxes with class labels and confidence scores

**Characteristics**:
- Fast inference speed
- Pre-trained on COCO dataset (80 classes)
- Detects objects with bounding boxes
- High accuracy for common objects

**Use Cases**:
- Real-time object detection
- When speed is critical
- General object recognition

### SAM v3 (Segment Anything Model)

**Model**: SAM 3 (`sam3.pt`)

**Purpose**: Zero-shot image segmentation with text prompts

**Output**: Pixel-level segmentation masks

**Characteristics**:
- Precise pixel-level segmentation
- Can segment arbitrary objects using text descriptions
- Supports text prompts (e.g., "person", "car", "face")
- More detailed than bounding boxes
- Direct text-to-segmentation without requiring object detection first

**Use Cases**:
- Precise object boundaries
- When pixel-level accuracy is needed
- Segmentation with natural language descriptions
- Finding all instances of a concept in an image

> [!IMPORTANT]
> 
> **SAM 3 Model Weights Required** (only for Ultralytics implementation): 
> 
> - **Ultralytics mode**: Requires `sam3.pt` model weights. Unlike other Ultralytics models, SAM 3 weights are not automatically downloaded. You must:
>   1. Request access for the model weights on the [SAM 3 model page on Hugging Face](https://huggingface.co/facebook/sam3)
>   2. Once approved, download the `sam3.pt` file
>   3. Place the downloaded `sam3.pt` file in the `app/` directory (`fast-vision/app/sam3.pt`)
> 
> - **Meta mode**: Does **not** require `sam3.pt` - it uses the model built from the Meta SAM3 package. You can use Meta mode without downloading any model weights.
> 
> The application will automatically look for `sam3.pt` in the `app/` directory when using Ultralytics mode.

**Note**: This implementation uses `SAM3SemanticPredictor` which supports text prompts directly, allowing you to segment objects by describing them in natural language (e.g., "person", "person with red cloth", "car").

> [!NOTE]
> 
> **SAM Implementation Options**: You can choose between two implementations via the `SAM_IMPLEMENTATION` environment variable:
> 
> 1. **Ultralytics** (default): Uses `SAM3SemanticPredictor` from `ultralytics.models.sam` - supports text prompts directly. Requires Ultralytics version 8.3.237 or later and the `sam3.pt` model weights from Hugging Face. Set `SAM_IMPLEMENTATION=ultralytics` in `.env`.
> 2. **Official Meta**: Direct implementation with more features. Set `SAM_IMPLEMENTATION=meta` in `.env`. The Docker image includes Meta SAM3 pre-installed, so no additional installation is needed when using Docker. For local development without Docker, install: `pip install 'git+https://github.com/facebookresearch/sam3.git'`. See [example notebook](https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_predictor_example.ipynb).
> 
> **⚠️ Hugging Face Authentication Required for Meta SAM3**: The Meta SAM3 model (`facebook/sam3`) is a gated repository on Hugging Face, which means you need to authenticate to access it. Follow these steps:
> 
> 1. **Get a Hugging Face token**:
>    - Go to https://huggingface.co/settings/tokens
>    - Create a new token with "Read" permissions
>    - Copy the token
> 
> 2. **Request access to the model**:
>    - Visit https://huggingface.co/facebook/sam3
>    - Click "Agree and access repository" to request access
>    - Wait for approval (usually instant or within a few hours)
> 
> 3. **Authenticate** (choose one method):
> 
>    **Option A: Environment variable** (recommended for Docker):
>    ```bash
>    # Add to your .env file:
>    HF_TOKEN=your_token_here
>    ```
> 
>    **Option B: Hugging Face CLI**:
>    ```bash
>    # Install huggingface_hub if not already installed
>    pip install huggingface_hub
> 
>    # Login via CLI
>    huggingface-cli login
>    # Enter your token when prompted
>    ```
> 
>    **Option C: Set environment variable directly**:
>    ```bash
>    export HF_TOKEN=your_token_here
>    ```
> 
> 4. **Verify authentication**:
>    ```bash
>    # Test if you can access the model
>    huggingface-cli whoami
>    ```
> 
> If authentication fails, the application will automatically fall back to the Ultralytics SAM3 implementation.
> 
> **Troubleshooting**: If you get `TypeError: 'SimpleTokenizer' object is not callable` with Ultralytics, install the correct CLIP package:
> ```bash
> pip uninstall clip -y
> pip install git+https://github.com/ultralytics/CLIP.git
> ```

## Development

### Project Structure

```
fast-vision/
├── app/
│   ├── main.py              # FastAPI application and endpoints
│   └── static/
│       ├── index.html       # Web interface
│       ├── script.js        # Frontend JavaScript
│       └── style.css        # Styling
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Docker Compose configuration
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

### Development Environment

#### Using WSL (Windows Subsystem for Linux)

1. **Install WSL**:
   ```powershell
   wsl --install
   ```

2. **Install Docker Desktop**:
   - Download from [Docker Desktop for Windows](https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe)
   - Enable WSL 2 integration: Settings → Resources → WSL Integration → Enable integration

3. **Use VS Code with WSL extension**:
   - Install [Remote - WSL](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-wsl)
   - Open project in WSL: `code .` from WSL terminal

### Key Concepts

#### FastAPI Endpoints

An endpoint in FastAPI is a Python function decorated with route decorators (`@app.get`, `@app.post`, etc.) that handles HTTP requests. It processes the request, performs operations, and returns a response to the client.

**Example**:
```python
@app.post("/detect")
def detect_objects():
    # Process request
    # Return response
    return {"detections": [...]}
```

#### ASGI and Uvicorn

- **ASGI** (Asynchronous Server Gateway Interface): Protocol for async Python web applications
- **Uvicorn**: ASGI server that manages web connections and allows FastAPI to handle requests asynchronously

#### Static Files

FastAPI can serve static files (HTML, CSS, JavaScript) from a directory using `StaticFiles`. In this project, static files are served from `/static`.

### Code Style

- **Python**: Follow PEP 8 (4-space indentation, 79-char lines)
- **Functions**: Use type hints and docstrings
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes
- **Imports**: Grouped (stdlib, third-party, local)

### Performance Optimization

#### GPU Acceleration

The application automatically detects and uses CUDA if available:

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO('yolo11n.pt').to(device)
```

**Requirements for GPU**:
- NVIDIA GPU with CUDA support
- CUDA toolkit installed
- PyTorch with CUDA support

#### Model Selection

- **YOLO11n**: Fastest, good for real-time
- **SAM Base**: Balanced speed/accuracy
- **SAM Large**: More accurate but slower (change `sam_b.pt` to `sam_l.pt`)

### Dependencies Management

**Generating requirements.txt**:

For project-specific dependencies only:
```bash
pipreqs /opt/fast-vision/app --force
```

For all installed packages:
```bash
pip freeze > requirements.txt
```

> **Note**: `requirements.txt` should be in the same directory as `Dockerfile` for Docker builds.

## References

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [Segment Anything Model (SAM)](https://segment-anything.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Docker Documentation](https://docs.docker.com/)