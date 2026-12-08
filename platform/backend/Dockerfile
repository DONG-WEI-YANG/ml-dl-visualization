FROM python:3.11-slim

WORKDIR /app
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

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
