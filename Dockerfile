# Mann-o-meter: Flask + Sentence-BERT on ONNX Runtime (CPU, no PyTorch).
#   docker build -t mannometer .
#   docker run -p 8000:8000 -e SECRET_KEY=change-me mannometer
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface \
    NLTK_DATA=/home/app/nltk_data

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

USER app
# Bake the language model and NLTK data into the image: containers start offline, with no download on boot.
COPY --chown=app:app chatbot.py .
RUN python -c "import chatbot; chatbot.download_assets()"
COPY --chown=app:app . .

ENV HF_HUB_OFFLINE=1 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/healthz')" || exit 1
CMD ["sh", "-c", "exec gunicorn app:app --preload --bind 0.0.0.0:${PORT} --workers ${WEB_CONCURRENCY:-2} --threads ${THREADS:-4} --timeout 60 --access-logfile -"]
