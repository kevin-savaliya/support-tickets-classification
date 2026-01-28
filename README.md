# Support Ticket Classification MLOps Pipeline

![MLOps](https://img.shields.io/badge/MLOps-End--to--End-blue)
![Python](https://img.shields.io/badge/Python-3.9%2B-green)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployment-teal)

This repository contains a professional, end-to-end MLOps workflow for classifying support tickets. It demonstrates how to productionize machine learning models using industry-standard tools and practices.

## 🚀 Key Features

-   **Multi-Model Training**: automated training of a Baseline (Logistic Regression) vs. Candidate (DistilBERT Transformer).
-   **Experiment Tracking**: Full integration with **MLflow** to track metrics, parameters, and artifacts.
-   **Conditional Deployment**: automated gating logic that only promotes the Candidate model if it outperforms the Baseline on F1-Score.
-   **Model Registry**: Automatic versioning and staging (Staging/Production).
-   **Interactive Dashboard**: A **Streamlit** dashboard for side-by-side model comparison and real-time inference testing.
-   **Containerization**: **Docker** support for portable API deployment.
-   **Reproducibility**: One-click pipeline script (`pipeline.ps1` / `pipeline.sh`) to reproduce the entire experiment.

## 📂 Project Structure

```
.
├── datasets/               # Dataset storage (auto-downloaded)
├── src/                    # Source code
│   ├── train_baseline.py   # Baseline model training (TF-IDF + LogReg)
│   ├── train_candidate.py  # Candidate model training (DistilBERT)
│   ├── compare_and_gate.py # Gating logic implementation
│   ├── dashboard.py        # Streamlit comparison dashboard
│   └── api.py              # FastAPI inference application
├── Dockerfile              # Docker configuration
├── pipeline.ps1            # Windows automation script
├── pipeline.sh             # Linux/Mac automation script
├── requirements.txt        # Dependencies
└── README.md               # Documentation
```

## 🛠️ Setup & Usage

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### 1. Run the Full MLOps Pipeline
Execute the automated pipeline to download data, train models, compare them, and prepare for deployment.

**Windows (PowerShell):**
```powershell
.\pipeline.ps1
```

**Linux/Mac:**
```bash
bash pipeline.sh
```

### 2. Visualize Results (Dashboard)
Launch the interactive dashboard to convince stakeholders (or interviewers):
```bash
streamlit run src/dashboard.py
```
*Features: Metric comparison charts, live text classification demo.*

### 3. Track Experiments (MLflow)
Inspect detailed logs and model artifacts:
```bash
mlflow ui
```
*(Open http://localhost:5000)*

### 4. Serve the API
Run the production-ready REST API:
```bash
uvicorn src.api:app --reload
```
*Endpoint: `POST /predict`*

**Docker Run:**
```bash
docker build -t ticket-classifier .
docker run -p 8000:8000 -v ${PWD}/mlruns:/app/mlruns ticket-classifier
```

## 🧠 Models Implemented

| Model | Type | Description |
|-------|------|-------------|
| **Baseline** | `sklearn` | TF-IDF Vectorizer + Logistic Regression. Fast, explainable baseline. |
| **Candidate** | `transformers` | HuggingFace **DistilBERT**. Fine-tuned for semantic understanding of ticket text. |

## 🧪 Example API Usage

**Request:**
```json
POST /predict
{
  "description": "My internet connection is very slow and drops frequently."
}
```

**Response:**
```json
{
  "ticket_type": "Performance Issues",
  "confidence": 0.98
}
```
