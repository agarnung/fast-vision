# fast-vision

A FastAPI-based CV casual application

Esto es puramente para aprender sobre FastAPI y desarrollo backend y aaS (aaplications as service).

# Lanzar la aplicación

## Sin Docker

Creamos un entorno virtual en el que instalaremos todos los paquetes de Python: `python3 -m venv fast-vision-env`

Dependencias: o bien instalar las de `requirements.txt` o bien (como se hizo antes de que el `requirements.txt` hubiera sido creado), instalarlas manualmente dentro del entorno virtual: `pip install fastapi uvicorn opencv-python ultralytics`. Para usar solamente aquellas dependencias utilizadas en el proyecto y no todas las instaladas en el entorno virtual, suamos: `pipreqs /opt/fast-vision/app --force`, de lo contrario usaríamos `pip freeze > requirements.txt`. El `requirements.txt debe estar en el mismo directorio que el Dockerfile, según la configuración que le dimos.

Para lanzar la apliación en local, ejecutamos el siguiente comando, desde la carpeta `app.py` (la instancia de FastAPI se llama app):

```bash
uvicorn yolov8_api:app --reload
```

O si se quiere especificar el puerto o la dirección:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8080
```

## Con Docker

Para lanzar la aplicación contenedorizada dentro de Docker, construimos y ejecutamos el contenedor con `docker-compose up --build`; esto iniciará la aplicación y se podrá acceder a la documentación interactiva desde `http://localhost:8000/docs`.

Una vez que has construida y ejecutada la aplicación Docker por primera vez, no es necesario reconstruirla cada vez que se quiera ejecutar, a menos que se hayan realizado cambios específicos en el código o la configuración del Dockerfile o el `requirements.txt`. En su caso, bastaría con ejecutar `docker-compose up` o en segundo plano/detached mode, `docker-compose up -d`.

# Para el desarrollador

## Arquitectura del sistema

```
+------------+           Solicitud HTTP           +-------------+
|            | --------------------------------> |             |
|  Cliente   |                                   |   Servidor  |
| (Navegador |                                   |   (FastAPI) |
|   o App)   | <-------------------------------- |             |
+------------+           Respuesta HTTP          +-------------+
                                                  |
                                                  v
                                       +-----------------------+
                                       |   Captura de Fotogramas|
                                       |   desde Transmisión    |
                                       |   en Vivo (OpenCV)     |
                                       +-----------------------+
                                                  |
                                                  v
                                       +-----------------------+
                                       |   Detección de Objetos |
                                       |   (YOLOv8)             |
                                       +-----------------------+
                                                  |
                                                  v
                                       +-----------------------+
                                       |   Preparación de la    |
                                       |   Respuesta (JSON)     |
                                       +-----------------------+
```
                                
1. Cliente: Su fin de obtener información sobre los objetos detectados en la transmisión en vivo y mostrarlos por pantalla.
    - Realiza una solicitud HTTP GET o POST al servidor en el endpoint /detect. 
1. Servidor (FastAPI): Recibe la solicitud del cliente en un endpoint específico, por ejemplo, /detect.
    - Captura un fotograma de la transmisión en vivo desde la URL pública utilizando OpenCV.
    - Procesa el fotograma con el modelo YOLOv8 para detectar objetos.
    - Organiza los resultados de la detección en un formato estructurado (por ejemplo, JSON) que incluye información como el tipo de objeto, la confianza de la detección y las coordenadas del objeto en la imagen.
    - Envía la respuesta al cliente en el formato acordado.
2. Cliente:
    - Recibe la respuesta del servidor.
    - Utiliza la información redibida para mostrar los resultados en la interfaz de usuario o realiza acciones adicionales según la lógica de la aplicación.

| Endpoint       | Método | Descripción                                           | Entrada             | Salida                             | Observaciones                              |
|----------------|--------|-------------------------------------------------------|----------------------|-------------------------------------|---------------------------------------------|
| `/`            | GET    | Verifica que el servidor esté activo                  | Ninguna              | JSON con mensaje de estado          | Útil para pruebas rápidas                   |
| `/detect`      | POST   | Realiza inferencia sobre un frame del stream de video| Ninguna              | JSON con objetos detectados         | Guarda el frame con resultados en memoria   |
| `/image`       | GET    | Devuelve el último frame con resultados dibujados     | Ninguna              | Imagen JPEG                         | Requiere haber ejecutado `/detect` primero  |

| Acción del usuario          | Método | Endpoint     | Descripción                                       |
|----------------------------|--------|--------------|---------------------------------------------------|
| Iniciar inferencia         | POST   | `/detect`    | Ejecuta detección y guarda frame resultante       |
| Mostrar imagen con resultados | GET    | `/image`     | Refresca el `<img>` o `<canvas>` en frontend      |
| Verificar servidor         | GET    | `/`          | Muestra mensaje de estado                         |

## Entorno de desarrollo

Usamos WSL para Windows; desde PowerShell: `wsl --install` 

Usamos docker para contener todo el proyecto, de manera que baste con ejecutar el docker para lanzarlo y no tengamos que instalar nada ni lanzar el servidor en local. [Instalar Docker Desktop para Windows](https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe?utm_source=docker&utm_medium=webreferral&utm_campaign=dd-smartbutton&utm_location=module). Cabe decir que puede ser necesario habilitar la integración de Docker Destop con WSL 2 (Configuration => Resources => WSL Integration => Enable integration with my default WSL distro)

Usamos [Visual Studio Code](https://code.visualstudio.com/) con la [extensión WSL](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-wsl).

Usamos FastAPI, que es un framework web moderno y asíncrono desarrollado en Python, diseñado para construir APIs de forma rápida y eficiente. Su rendimiento es comparable al de tecnologías altamente optimizadas como Node.js y Go, lo que lo hace ideal para aplicaciones de alto rendimiento. Gracias a su arquitectura asíncrona, permite manejar múltiples solicitudes de manera concurrente, superando en eficiencia a frameworks sincrónicos como Flask. Además, ofrece soporte nativo para validación automática de datos (pydantic), documentación interactiva (hecha con openAPI) y tipado estático, lo que mejora la productividad del desarrollo y la calidad del código

> [!NOTE]
> 
> Endpoint en FastAPI
> 
> Un edpoint es una función de Python que define una ruta para manejar una petición HTTP. Esta función se utiliza para procesar la solicitud, realizar operaciones y devolver una respuesta al cliente. En esencia, un endpoint es el punto de acceso que el cliente utiliza para interactuar con la aplicación FastAPI.

Usamos, uvicorn, que es un servidor web compatible con ASGI (interfaz de puerta de enlace de servidor asíncrono) que gestiona las conexiones web desde el navegador o el cliente API y permite que FastAPI gestione la solicitud.

Para averiguar la URL de la transmisión del [vídeo público](https://www.webcamsdeasturias.com/asturias/centro/gijon/gijon/playa-de-san-lorenzo-el-tostaderu-hd/133/), inspeccionamos (F12) la red por transmisiones de archivos tipo `.m3u8`.

> [!TIP]
> Ejemplos de URLs:
> 
> https://lon.rtsp.me/e-YxN96polw0snE9up1rlw/1746890270/hls/akBSN4td.m3u8?ip=77.224.145.50
> 
> https://lon.rtsp.me/pL9LzeVBkJY5bWsSNpGP-g/1746890074/hls/67Q26etY.m3u8?ip=77.224.145.50

Para el frontend simple, FastAPI permite servir archivos estáticos como imágenes, CSS y HTML desde un directorio `static`.

TODO => DECIR SOBRE... Utilizamos una GPU compatible con CUDA y optimizar el modelo YOLOv8 para lograr una detección en tiempo real.

# References

- https://www.youtube.com/watch?v=JEY66vt8zXg.O
- https://www.youtube.com/watch?v=4G89wNRY4Ao

# TODO

- https://www.linkedin.com/posts/chiheb-ben-cheikh-448552221_docker-devops-nodejs-activity-7328142088833794049-6LS8?utm_source=share&utm_medium=member_android&rcm=ACoAAFXLzVABTf15btKvx3DmtCu91bAxFIwl-gs Usar estas técnicas para acelerar y reducir tamaño y anotar readme donde use docker
