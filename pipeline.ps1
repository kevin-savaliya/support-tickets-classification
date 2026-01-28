
$ErrorActionPreference = "Stop"

Write-Host "============================================="
Write-Host "   Support Ticket Classification Pipeline    "
Write-Host "============================================="

try {
    # 0. Setup
    Write-Host "[0] Installing dependencies..."
    pip install -r requirements.txt
    if (-not (Test-Path "mlruns")) {
        New-Item -ItemType Directory -Force -Path mlruns | Out-Null
    }

    # 1. Data
    Write-Host "[1] Checking dataset..."
    if (-not (Test-Path "datasets/all_tickets.csv")) {
        Write-Host "Dataset not found. Running download script..."
        python 1_download_dataset.py
        if ($LASTEXITCODE -ne 0) { throw "Data download script failed." }
    } else {
        Write-Host "Dataset found."
    }

    # 2. Baseline
    Write-Host "[2] Training Baseline Model..."
    python src/train_baseline.py
    if ($LASTEXITCODE -ne 0) { throw "Baseline training failed." }

    # 3. Candidate
    Write-Host "[3] Training Candidate Model (DistilBERT)..."
    python src/train_candidate.py
    if ($LASTEXITCODE -ne 0) { throw "Candidate training failed." }

    # 4. Compare & Gate
    Write-Host "[4] Comparing Models..."
    python src/compare_and_gate.py
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Gating passed. Proceeding to deployment packaging."
        
        # 5. Build Docker
        Write-Host "[5] Building Docker Image..."
        docker build -t support-ticket-classifier:latest .
        if ($LASTEXITCODE -ne 0) { throw "Docker build failed." }
        
        Write-Host "Pipeline Complete! Docker image 'support-ticket-classifier:latest' is ready."
        Write-Host "Run it with: docker run -p 8000:8000 -v ${PWD}/mlruns:/app/mlruns support-ticket-classifier:latest"
    } else {
        Write-Host "Pipeline Stopped: Candidate model rejected (or comparison error)."
        exit 1
    }

} catch {
    Write-Host "Error: $_"
    exit 1
}
