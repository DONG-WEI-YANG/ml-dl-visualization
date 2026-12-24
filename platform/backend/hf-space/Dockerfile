FROM python:3.11-slim

WORKDIR /app

# Small language model for the AI tutor. Early layer: rebuilt only when the pins change.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 openssl && rm -rf /var/lib/apt/lists/*
COPY scripts/fetch_slm.py /tmp/fetch_slm.py
RUN python /tmp/fetch_slm.py /opt/slm && chmod -R a+rX /opt/slm && /opt/slm/llama/llama-server --version
ENV SLM_SERVER_BIN=/opt/slm/llama/llama-server SLM_MODEL_PATH=/opt/slm/model.gguf SLM_MODEL_NAME=Qwen3-1.7B-Q4_K_M SLM_THREADS=2

ENV APP_ENV=production DATABASE_PATH=/data/app.db CURRICULUM_DIR=/app/curriculum

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Train local NLP models from source and cache the embedding model inside the image
# (deployments never ship pickles). HF_HOME is shared by build and runtime users.
ENV HF_HOME=/app/.hf-cache
RUN python scripts/build_nlp_models.py && chmod -R a+rwX /app/data /app/.hf-cache

# Create data directory
RUN mkdir -p /data

EXPOSE 7860

CMD ["python", "scripts/start_persistent.py"]
