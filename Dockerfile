# All three models (fertilizer, rice disease, rice pest) on a CPU. Needs about 2 GB of memory.
# Not needed for the fertilizer-only service on Render, which uses render.yaml.
FROM python:3.13-slim

# OpenCV (pulled in by Ultralytics) needs these two system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-vision.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY app ./app

ENV MODELS=fertilizer,disease,pest \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
