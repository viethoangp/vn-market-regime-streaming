# FastAPI phục vụ model regime (serving/regime_api.py). Code và model mount từ repo, không copy vào image.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 REGIME_MODEL_DIR=/models
WORKDIR /app
CMD ["uvicorn", "serving.regime_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
