# ============================
# Base image
# ============================
FROM python:3.10-slim

# ============================
# Environment variables
# ============================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ============================
# Working directory
# ============================
WORKDIR /app

# ============================
# Install system dependencies
# ============================
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ============================
# Install Python dependencies
# ============================
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# ============================
# Copy FastAPI application
# ============================
COPY app/ app/

# ============================
# Expose port (Hugging Face standard)
# ============================
EXPOSE 7860

# ============================
# Run FastAPI
# ============================
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
