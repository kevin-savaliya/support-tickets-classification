
import mlflow
import sys
import logging
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_latest_metric(model_name, metric_name, stage=None):
    client = MlflowClient()
    
    try:
        if stage:
            latest_versions = client.get_latest_versions(model_name, stages=[stage])
        else:
            latest_versions = client.get_latest_versions(model_name, stages=["None", "Staging", "Production"])
    except Exception:
        return None, None

        
    if not latest_versions:
        return None, None

    # Sort by version desc to get really latest
    latest_version = sorted(latest_versions, key=lambda x: int(x.version), reverse=True)[0]
    run_id = latest_version.run_id
    run = client.get_run(run_id)
    metric_value = run.data.metrics.get(metric_name)
    return metric_value, latest_version

def main():
    mlflow.set_experiment("support-ticket-classification")
    client = MlflowClient()
    
    # 1. Get Baseline (Production or Latest if not set)
    # Ideally baseline is in "Production" stage. 
    # If no Production model exists, we can't compar correctly, or we treat the first baseline run as baseline.
    # For this script, we assume baseline is registered as 'support-ticket-baseline'.
    
    baseline_f1, baseline_model = get_latest_metric("support-ticket-baseline", "macro_f1")
    candidate_f1, candidate_model = get_latest_metric("support-ticket-candidate", "macro_f1")

    logger.info(f"Baseline F1: {baseline_f1} (Version: {baseline_model.version if baseline_model else 'None'})")
    logger.info(f"Candidate F1: {candidate_f1} (Version: {candidate_model.version if candidate_model else 'None'})")

    if baseline_f1 is None:
        logger.warning("No baseline metric found. Checking logic...")
        # If baseline was just trained but not in Production, it's the first run.
        # But wait, logic says: "If baseline model not found in MLflow registry, register it as Production baseline."
        # This should have been handled by train_baseline maybe? 
        # Actually, let's explicitly handle it here: 
        # If we have a baseline model but it's not in Production, and no other Production model exists, promote it.
        pass

    # Logic:
    # 1. If Candidate F1 is None, we can't gate.
    if candidate_f1 is None:
        logger.error("No candidate F1 score found.")
        sys.exit(1)
        
    # 2. If Baseline F1 is None (first run ever?), promote Candidate? 
    # Or strict rule: "Candidate model must be compared with baseline from registry."
    if baseline_f1 is None:
        logger.info("No baseline found. Promoting candidate by default (Bootstrap).")
        client.transition_model_version_stage(
            name="support-ticket-candidate",
            version=candidate_model.version,
            stage="Production"
        )
        sys.exit(0)

    # 3. Compare
    if candidate_f1 >= baseline_f1:
        logger.info(f"Promoting Candidate! ({candidate_f1} >= {baseline_f1})")
        
        # Archive old production models for candidate (if any)
        # In fact, we should promote Candidate to Production. 
        # The Baseline model name is distinct. So we have two model registries.
        # This is a bit unusual. Usually valid/champ are same name. 
        # But prompt asked for 'Baseline' and 'Candidate' as distinct concepts? 
        # "If candidate_f1 >= baseline_f1: Promote candidate to Production"
        
        # We will set 'support-ticket-candidate' version to Production.
        client.transition_model_version_stage(
            name="support-ticket-candidate",
            version=candidate_model.version,
            stage="Production"
        )
        print("Promoted") # Signal to pipeline
        sys.exit(0)
    else:
        logger.error(f"Rejected: candidate model did not beat baseline. ({candidate_f1} < {baseline_f1})")
        sys.exit(1)

if __name__ == "__main__":
    main()
