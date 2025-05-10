# Usa imagen base oficial de Python
FROM python:3.12

# Instala dependencias del sistema (OpenCV requiere libgl1)
RUN apt-get update && apt-get install -y libgl1

# Establece directorio de trabajo
WORKDIR /app

# Copia e instala dependencias de Python
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --default-timeout=100 --no-cache-dir -r requirements.txt

# Copia el resto del código
COPY ./app /app/app

# Ejecuta el servidor Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
