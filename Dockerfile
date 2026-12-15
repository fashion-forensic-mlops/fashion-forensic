FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    FASHION_FORENSIC_REPO=/app \
    FASHION_FORENSIC_MODEL_DIR=/models \
    PORT=7860

WORKDIR /app

COPY requirements-serving.txt /app/requirements-serving.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements-serving.txt

COPY configs/images.yaml /app/configs/images.yaml
COPY src/coldstart /app/src/coldstart
COPY serving /app/serving
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /models \
    && chown appuser:appuser /models

USER appuser
EXPOSE 7860
VOLUME ["/models"]

CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "7860"]
