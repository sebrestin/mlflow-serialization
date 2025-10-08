FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (curl for health checks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY model_definition.py .
COPY train.py .
COPY predict.py .

# Create directory for MLflow artifacts
RUN mkdir -p /app/mlruns

# Default command
CMD ["python", "train.py"]

