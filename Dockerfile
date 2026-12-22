FROM python:3.11-slim

WORKDIR /app

# Dependency sistem untuk beberapa library Python
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install dependency Python
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy source code dan model
COPY src/ ./src/
COPY models/ ./models/

# Jalankan pemeriksaan import
CMD ["python", "-c", "from src.prediction import predict_churn, daftar_prioritas; print('Package 1 siap digunakan!')"]