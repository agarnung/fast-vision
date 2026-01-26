# Usar imagen base slim de Python (más ligera)
FROM python:3.12-slim

# Instalar dependencias del sistema y limpiar cache en un solo paso
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Establecer directorio de trabajo
WORKDIR /app

# Copiar e instalar dependencias de Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --default-timeout=200 --retries=3 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir --default-timeout=100 fastapi==0.115.12 numpy==2.2.5 opencv_python==4.11.0.86 ultralytics>=8.3.237 uvicorn==0.34.2 einops>=0.7.0 decord>=0.6.0 pycocotools>=2.0.0 && \
    pip install --no-cache-dir 'git+https://github.com/facebookresearch/sam3.git' && \
    pip install --no-cache-dir matplotlib scikit-learn

# Verificar que PyTorch tenga soporte CUDA (si está disponible)
RUN python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Copiar el resto del código (incluye app/ y sam3.pt si está en app/)
COPY ./app /app/app

# Ejecutar el servidor Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
