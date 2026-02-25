FROM python:3.11-slim

LABEL maintainer="mlops-crypto"
LABEL description="Time-series crypto direction prediction pipeline"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY config.yaml .
COPY src/ ./src/
COPY data/ ./data/

# Create output directories
RUN mkdir -p logs/plots src/models

# Default command: run the full pipeline
CMD ["sh", "-c", "\
    echo '=== Step 1/3: Feature Engineering ===' && \
    python src/features.py && \
    echo '=== Step 2/3: Model Training ===' && \
    python src/train.py && \
    echo '=== Step 3/3: Evaluation ===' && \
    python src/evaluate.py && \
    echo '=== Pipeline Complete ===' \
"]
