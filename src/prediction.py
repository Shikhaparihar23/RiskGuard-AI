import os
import pickle
import pandas as pd
import numpy as np

# Absolute or relative paths
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "risk_model.pkl")

def get_prediction_pipeline():
    """
    Loads the trained model pipeline. If it does not exist,
    triggers model training.
    """
    if not os.path.exists(MODEL_PATH):
        # Import here to avoid circular dependencies
        from src.model_training import train_model
        print("Model file not found. Running training script...")
        train_model()
        
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    return pipeline

def predict_case(input_data):
    """
    Predicts the risk level and risk score for a single case dictionary.
    
    Parameters:
        input_data (dict): Input case features:
            - transaction_amount (float)
            - category (str)
            - previous_issues (int)
            - failed_attempts (int)
            - delay_days (int)
            - unusual_activity (str) ("Yes", "No")
            - customer_age (int)
            
    Returns:
        dict: Containing predicted risk_level, risk_score, and probabilities.
    """
    pipeline = get_prediction_pipeline()
    
    # Ensure correct data types
    df_data = {
        "transaction_amount": [float(input_data["transaction_amount"])],
        "category": [str(input_data["category"])],
        "previous_issues": [int(input_data["previous_issues"])],
        "failed_attempts": [int(input_data["failed_attempts"])],
        "delay_days": [int(input_data["delay_days"])],
        "unusual_activity": [str(input_data["unusual_activity"])],
        "customer_age": [int(input_data["customer_age"])]
    }
    
    df = pd.DataFrame(df_data)
    
    # Predict class (e.g., 'Low', 'Medium', 'High')
    pred_class = pipeline.predict(df)[0]
    
    # Predict probabilities
    probs = pipeline.predict_proba(df)[0]
    class_probs = dict(zip(pipeline.classes_, probs))
    
    p_low = class_probs.get("Low", 0.0)
    p_med = class_probs.get("Medium", 0.0)
    p_high = class_probs.get("High", 0.0)
    
    # Calculate a continuous score representing expected risk
    # Low class centers around 18, Medium around 55, High around 85
    expected_score = p_low * 18.0 + p_med * 55.0 + p_high * 85.0
    
    # Calibrate to ensure 100% range consistency with predicted class
    if pred_class == "Low":
        # Must be in [0, 39]
        risk_score = min(39.0, expected_score)
        risk_score = max(5.0, risk_score)  # baseline representation
    elif pred_class == "Medium":
        # Must be in [40, 69]
        risk_score = max(40.0, min(69.0, expected_score))
    else:  # High
        # Must be in [70, 100]
        risk_score = max(70.0, expected_score)
        risk_score = min(99.5, risk_score)  # cap slightly below 100 for modesty
        
    return {
        "risk_level": pred_class,
        "risk_score": round(risk_score, 1),
        "probabilities": {k: float(v) for k, v in class_probs.items()}
    }
