# Venice Router - Production Dockerfile
# Lightweight CPU-only service - no GPU required

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY venice_router/ ./venice_router/

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser
USER appuser

# Configuration
ENV PORT=8080
ENV PYTHONUNBUFFERED=1
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/v1/health')" || exit 1

# Run with uvicorn - 2 workers is plenty for this lightweight service
CMD ["uvicorn", "venice_router.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
