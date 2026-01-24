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
    pip install --no-cache-dir --default-timeout=100 -r requirements.txt && \
    pip install --no-cache-dir 'git+https://github.com/facebookresearch/sam3.git' && \
    pip install --no-cache-dir matplotlib scikit-learn

# Copiar el resto del código (incluye app/ y sam3.pt si está en app/)
COPY ./app /app/app

# Ejecutar el servidor Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
