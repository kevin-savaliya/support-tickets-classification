
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, accuracy_score
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data(filepath):
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath, dtype=str)
    # Filter out classes with too few samples to avoid split errors
    min_samples = 10 
    col_to_predict = "ticket_type"
    counts = df[col_to_predict].value_counts()
    valid_classes = counts[counts >= min_samples].index
    df = df[df[col_to_predict].isin(valid_classes)]
    
    # Fill NA
    df["body"] = df["body"].fillna("")
    df[col_to_predict] = df[col_to_predict].fillna("unknown")
    
    return df

def main():
    mlflow.set_experiment("support-ticket-classification")
    
    with mlflow.start_run(run_name="baseline_model"):
        # Parameters
        test_size = 0.2
        random_state = 42
        max_features = 5000
        dataset_path = os.path.join("datasets", "all_tickets.csv")

        mlflow.log_params({
            "model_type": "baseline",
            "algorithm": "LogisticRegression",
            "test_size": test_size,
            "random_state": random_state,
            "max_features": max_features
        })

        # Load Data
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please run download script.")
            
        df = load_data(dataset_path)
        X = df["body"]
        y = df["ticket_type"]

        logger.info("Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Build Pipeline
        logger.info("Training model...")
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=max_features, stop_words='english')),
            ('clf', LogisticRegression(max_iter=1000, random_state=random_state))
        ])

        pipeline.fit(X_train, y_train)

        # Evaluate
        logger.info("Evaluating...")
        y_pred = pipeline.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        logger.info(f"Accuracy: {acc}")
        logger.info(f"Macro F1: {macro_f1}")
        
        mlflow.log_metrics({
            "accuracy": acc,
            "macro_f1": macro_f1
        })

        # Log Model
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name="support-ticket-baseline"
        )
        
        logger.info("Run Complete. Model registered as 'support-ticket-baseline'.")

if __name__ == "__main__":
    main()
