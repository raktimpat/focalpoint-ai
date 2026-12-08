# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    TORCH_HOME=/app/.cache/torch

WORKDIR /app

# ffmpeg is needed for the vertical-video tool.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bake the DeepLabv3 weights into the image so cold starts don't download ~240 MB.
RUN python -c "from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights as W; deeplabv3_resnet101(weights=W.DEFAULT)"

COPY app.py ./
COPY src ./src
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health', timeout=4)" || exit 1

# Hosts such as Render inject $PORT; default to 8501 locally.
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
