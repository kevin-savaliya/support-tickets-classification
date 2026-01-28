
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.pytorch
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TicketDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    return {
        'accuracy': acc,
        'macro_f1': macro_f1
    }

def load_data(filepath):
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath, dtype=str)
    
    # Filter out classes with too few samples
    min_samples = 10 
    col_to_predict = "ticket_type"
    counts = df[col_to_predict].value_counts()
    valid_classes = counts[counts >= min_samples].index
    df = df[df[col_to_predict].isin(valid_classes)]
    
    df["body"] = df["body"].fillna("")
    df[col_to_predict] = df[col_to_predict].fillna("unknown")
    return df

def main():
    mlflow.set_experiment("support-ticket-classification")
    
    with mlflow.start_run(run_name="candidate_model"):
        # Parameters
        test_size = 0.2
        random_state = 42
        model_name = "distilbert-base-uncased"
        epochs = 1 
        batch_size = 16
        dataset_path = os.path.join("datasets", "all_tickets.csv")

        mlflow.log_params({
            "model_type": "candidate",
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size
        })

        if not os.path.exists(dataset_path):
             raise FileNotFoundError(f"Dataset not found at {dataset_path}")

        df = load_data(dataset_path)
        
        # Encode Labels
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['ticket_type'])
        num_labels = len(le.classes_)
        
        # Save Label Mapping (optional, but good for reproducibility)
        label_mapping = {index: label for index, label in enumerate(le.classes_)}
        mlflow.log_dict(label_mapping, "label_mapping.json")

        X = df["body"].tolist()
        y = df["label"].tolist()

        logger.info("Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Tokenize (using a subset for demo speed if needed, but here we use full)
        logger.info("Tokenizing...")
        tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
        test_encodings = tokenizer(X_test, truncation=True, padding=True, max_length=128)

        train_dataset = TicketDataset(train_encodings, y_train)
        test_dataset = TicketDataset(test_encodings, y_test)

        # Model
        model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

        # Training Args
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no", # Save manually via MLflow
            use_cpu=not torch.cuda.is_available()
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics
        )

        logger.info("Training...")
        trainer.train()

        logger.info("Evaluating...")
        eval_result = trainer.evaluate()
        logger.info(f"Eval Result: {eval_result}")
        
        # Eval metrics keys usually 'eval_accuracy', 'eval_macro_f1'
        mlflow.log_metrics({
            "accuracy": eval_result.get("eval_accuracy"),
            "macro_f1": eval_result.get("eval_macro_f1")
        })

        # Log Model
        # Log the model with the tokenizer
        components = {
            "model": model,
            "tokenizer": tokenizer,
        }
        mlflow.transformers.log_model(
            transformers_model=components,
            artifact_path="model",
            registered_model_name="support-ticket-candidate"
        )
        
        logger.info("Run Complete. Model registered as 'support-ticket-candidate'.")

if __name__ == "__main__":
    main()
