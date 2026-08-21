import pandas as pd
import numpy as np
import os
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    confusion_matrix,
    classification_report
)

from src.data_processing import generate_synthetic_data, save_dataset

def train_model(data_path="data/risk_dataset.csv", model_path="models/risk_model.pkl", metrics_path="models/model_metrics.json"):
    """
    Trains a Random Forest Classifier to predict Risk Level.
    Saves the pipeline and evaluation metrics.
    """
    # Ensure parent directories exist
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    
    # Generate data if it does not exist
    if not os.path.exists(data_path):
        print("Data not found. Generating synthetic dataset...")
        df = generate_synthetic_data(num_samples=1000)
        save_dataset(df, data_path)
    else:
        print("Loading existing dataset...")
        df = pd.read_csv(data_path)
        
    # Features and target column
    feature_cols = [
        "transaction_amount", 
        "previous_issues", 
        "failed_attempts", 
        "delay_days", 
        "unusual_activity", 
        "customer_age", 
        "category"
    ]
    target_col = "risk_level"
    
    X = df[feature_cols]
    y = df[target_col]
    
    # 80/20 Stratified Split to maintain class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Set up preprocessing pipeline
    numerical_cols = ["transaction_amount", "previous_issues", "failed_attempts", "delay_days", "customer_age"]
    categorical_cols = ["unusual_activity", "category"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )
    
    # Define complete pipeline with Random Forest Classifier
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1))
    ])
    
    # Train the pipeline
    print("Training Random Forest model pipeline...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    
    classes = pipeline.classes_.tolist()
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Get feature importances
    rf_model = pipeline.named_steps["classifier"]
    importances = rf_model.feature_importances_.tolist()
    
    # Map encoded features back to their labels
    cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    encoded_cat_names = cat_encoder.get_feature_names_out(categorical_cols).tolist()
    feature_names = numerical_cols + encoded_cat_names
    
    # Aggregate importances to parent feature names for general overview
    raw_feature_importances = {}
    for name, imp in zip(feature_names, importances):
        base_feature = None
        for raw_col in feature_cols:
            if name.startswith(raw_col):
                base_feature = raw_col
                break
        if base_feature:
            raw_feature_importances[base_feature] = raw_feature_importances.get(base_feature, 0) + imp
        else:
            raw_feature_importances[name] = imp
            
    # Serialize trained pipeline
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
        
    # Serialize metrics to JSON
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classes": classes,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importances": raw_feature_importances,
        "encoded_feature_importances": dict(zip(feature_names, importances))
    }
    
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Model and metrics saved successfully. Test Accuracy: {accuracy:.4f}")
    return metrics

if __name__ == "__main__":
    # If run directly, train using relative paths
    train_model(
        data_path="../data/risk_dataset.csv",
        model_path="../models/risk_model.pkl",
        metrics_path="../models/model_metrics.json"
    )
