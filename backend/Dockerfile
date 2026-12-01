# ==============================================================================
# Forensic Vision Backend Dockerfile (Phase 28 Production Deployment)
# Multi-stage lightweight, secure container for FastAPI ML inference service
# ==============================================================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    DEVICE=cpu \
    PORT=8000 \
    HOST=0.0.0.0

# Install essential system dependencies (ffmpeg, libgl for OpenCV, curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend application code
COPY app/ ./app/
COPY models/ ./models/
COPY yolo26n.pt .

# Create necessary runtime directories
RUN mkdir -p uploads/images uploads/videos uploads/temporary results/forensic results/audit backend/monitoring/logs backend/monitoring/metrics backend/monitoring/drift backend/monitoring/alerts backend/monitoring/feedback

# Expose backend API port
EXPOSE 8000

# Container healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Production entrypoint
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
