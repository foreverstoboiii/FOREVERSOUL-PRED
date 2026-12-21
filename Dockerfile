FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs/config.example.yaml ./configs/config.example.yaml
COPY models/model_bundle.joblib ./models/model_bundle.joblib

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV FASTEMBED_CACHE_PATH=/tmp/fastembed_cache
ENV HF_HOME=/tmp/huggingface
EXPOSE 7860

CMD ["uvicorn", "fsp.web.server:app", "--host", "0.0.0.0", "--port", "7860"]
