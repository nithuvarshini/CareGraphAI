FROM python:3.12-slim

# Install Tesseract OCR and OpenCV runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy application code
COPY backend/ backend/
COPY frontend/ frontend/

# Ensure data/uploads exists and is writable (Hugging Face Spaces runs as non-root UID 1000)
RUN mkdir -p /app/data/uploads && chmod -R 777 /app/data

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "python -c \"import sys; sys.path.insert(0, 'backend'); import db; db.init_db()\" && exec gunicorn --chdir backend --bind 0.0.0.0:${PORT:-7860} --workers 2 --threads 4 --timeout 120 app:app"]
