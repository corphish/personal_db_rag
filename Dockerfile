# syntax=docker/dockerfile:1
FROM python:3.10-slim
WORKDIR /app

# 1. Install ONLY the core ML library first. 
RUN pip install --no-cache-dir sentence-transformers==2.7.0

# 2. Pre-download the model. Because this is placed ABOVE requirements.txt, 
# Docker will cache this massive step permanently unless you change the model itself!
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 3. Now copy your requirements file.
COPY requirements.txt .

# 4. Install the remaining packages using a BuildKit cache mount.
# This saves your pip downloads locally. If you add a new package later, 
# it only downloads the new one and reuses the rest from the cache.
RUN --mount=type=cache,target=/root/.cache/pip \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && pip install -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

# 5. Copy the lightweight application files last.
# Changing Python code will now ONLY rebuild this tiny fraction of a second step.
COPY main.py .
COPY facts.txt* ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]