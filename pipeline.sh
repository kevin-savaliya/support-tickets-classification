#!/bin/bash
set -e

echo "============================================="
echo "   Support Ticket Classification Pipeline    "
echo "============================================="

# 0. Setup
echo "[0] Installing dependencies..."
pip install -r requirements.txt
mkdir -p mlruns

# 1. Data
echo "[1] Checking dataset..."
if [ ! -f "datasets/all_tickets.csv" ]; then
    echo "Dataset not found. Downloading..."
    python 1_download_dataset.py
else
    echo "Dataset found."
fi

# 2. Baseline
echo "[2] Training Baseline Model..."
python src/train_baseline.py

# 3. Candidate
echo "[3] Training Candidate Model (DistilBERT)..."
# Note: This may take time on CPU
python src/train_candidate.py

# 4. Compare & Gate
echo "[4] Comparing Models..."
if python src/compare_and_gate.py; then
    echo "Gating passed. Proceeding to deployment packaging."
    
    # 5. Build Docker
    echo "[5] Building Docker Image..."
    docker build -t support-ticket-classifier:latest .
    
    echo "Pipeline Complete! Docker image 'support-ticket-classifier:latest' is ready."
    echo "Run it with: docker run -p 8000:8000 -v $(pwd)/mlruns:/app/mlruns support-ticket-classifier:latest"
else
    echo "Pipeline Stopped: Candidate model rejected."
    exit 1
fi
