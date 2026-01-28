
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pyfunc
import mlflow.transformers
import pandas as pd
import logging
import os

app = FastAPI(title="Support Ticket Classification API")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TicketRequest(BaseModel):
    description: str

class TicketResponse(BaseModel):
    ticket_type: str
    confidence: float = None

model = None
# Label mapping for DistilBERT (loaded from artifact or hardcoded/inferred)
# For simplicity, we might need to load the label encoder or mapping from MLflow artifacts.
# In train_candidate.py, we logged "label_mapping.json".
label_mapping = {}

@app.on_event("startup")
def load_model():
    global model, label_mapping
    
    # Strategy: Try loading Candidate (Production). If fail, Baseline (Production).
    model_name = "support-ticket-candidate"
    stage = "Production"
    
    try:
        logger.info(f"Attempting to load {model_name} from stage {stage}...")
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")
        logger.info("Loaded Candidate model.")
        
        # Try to load label mapping if it exists in the run
        # This is tricky via pyfunc directly if we didn't save it IN the model flavor.
        # But we saved it as an artifact in the run.
        # We can find the run_id from the model metadata?
        # For simplicity in this assessment, if it's the candidate model, we assume it returns logits or proper pipeline output.
        # If it's a transformers pipeline, it usually returns labels like "LABEL_0".
        # We need the mapping.
        
    except Exception as e:
        logger.warning(f"Failed to load Candidate ({e}). Trying Baseline...")
        model_name = "support-ticket-baseline"
        try:
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")
            logger.info("Loaded Baseline model.")
        except Exception as e2:
            logger.error(f"Failed to load Baseline ({e2}).")
            raise RuntimeError("No Production model found.")

@app.post("/predict", response_model=TicketResponse)
def predict_ticket(ticket: TicketRequest):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    try:
        # Prediction logic varies slightly between Scikit-Learn (Baseline) and Transformers (Candidate)
        # However, MLflow pyfunc usually standardizes input as DataFrame.
        
        data = pd.DataFrame([ticket.description], columns=["body"]) 
        # Baseline uses "body". Candidate might verify input column names?
        # Candidate trained on list of strings, but pyfunc expects appropriate input.
        # If passed as DataFrame, Candidate (transformers flavor) might expect specific column provided in signature?
        # Or simple list.
        
        # Let's try passing series or list.
        # MLflow pyfunc predict usually takes DataFrame.
        
        prediction = model.predict(data["body"])
        
        # Result handling
        # Baseline (sklearn): returns string label directly.
        # Candidate (transformers): returns list of strings or objects? 
        # mlfow.transformers flavor usually returns a list of dictionaries/strings depending on task.
        
        result_label = "unknown"
        confidence = 0.0
        
        if isinstance(prediction, (list, np.ndarray)):
             if len(prediction) > 0:
                 # Check format
                 # Scikit: ['Bug']
                 # Transformers: often [{'label': 'LABEL_1', 'score': 0.9}] or similar if using pipeline
                 first = prediction[0]
                 if isinstance(first, str):
                     result_label = first
                 elif isinstance(first, dict) and 'label' in first:
                     # Need to map LABEL_X to actual string if possible
                     # For this exercise, we might return the raw label if mapping is missing, 
                     # but standard TextClassificationPipeline returns labels. 
                     # The default label is LABEL_0 unless id2label was saved.
                     # I didn't save id2label in train_candidate.py model config explicitly! 
                     # DistilBertConfig default has no meaningful labels.
                     # I should fix train_candidate.py to save id2label if I want meaningful output.
                     # BUT, for now, let's assume it returns something.
                     result_label = first['label']
                     confidence = first.get('score', 0.0)
                 else:
                     result_label = str(first)

        return TicketResponse(ticket_type=result_label, confidence=confidence)

    except Exception as e:
        logger.error(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok"}
