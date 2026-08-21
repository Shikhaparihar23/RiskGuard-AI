import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=1000, random_seed=42):
    """
    Generates a synthetic demo dataset for RiskGuard AI.
    Features have a logical correlation with risk levels to allow
    the ML model to learn realistic patterns.
    """
    np.random.seed(random_seed)
    
    # Feature 1: case_id
    case_ids = [f"CASE-{1000 + i}" for i in range(num_samples)]
    
    # Feature 2: category
    categories = np.random.choice(
        ["Transfer", "Payment", "Withdrawal", "Account Setup", "Refund"],
        size=num_samples,
        p=[0.25, 0.35, 0.20, 0.10, 0.10]
    )
    
    # Feature 3: transaction_amount (higher amount -> higher risk)
    # Using exponential distribution to model realistic transaction amounts
    transaction_amounts = np.random.exponential(scale=1500, size=num_samples) + 10
    transaction_amounts = np.round(transaction_amounts, 2)
    
    # Feature 4: previous_issues (0 to 5, higher -> higher risk)
    previous_issues = np.random.choice(
        [0, 1, 2, 3, 4, 5],
        size=num_samples,
        p=[0.60, 0.20, 0.10, 0.05, 0.03, 0.02]
    )
    
    # Feature 5: failed_attempts (0 to 5, higher -> higher risk)
    failed_attempts = np.random.choice(
        [0, 1, 2, 3, 4, 5],
        size=num_samples,
        p=[0.70, 0.15, 0.08, 0.04, 0.02, 0.01]
    )
    
    # Feature 6: delay_days (0 to 30, higher -> higher risk)
    delay_days = np.random.choice(
        list(range(31)),
        size=num_samples,
        p=[0.3] + [0.7/30]*30
    )
    
    # Feature 7: unusual_activity (Yes/No, Yes -> higher risk)
    unusual_activity = np.random.choice(
        ["Yes", "No"],
        size=num_samples,
        p=[0.08, 0.92]
    )
    
    # Feature 8: customer_age (18 to 85)
    customer_ages = np.random.randint(18, 86, size=num_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        "case_id": case_ids,
        "category": categories,
        "transaction_amount": transaction_amounts,
        "previous_issues": previous_issues,
        "failed_attempts": failed_attempts,
        "delay_days": delay_days,
        "unusual_activity": unusual_activity,
        "customer_age": customer_ages
    })
    
    # Calculate Risk Score (synthetic mapping with noise)
    scores = np.ones(num_samples) * 15
    category_risk = {"Transfer": 8, "Withdrawal": 12, "Payment": 2, "Refund": 6, "Account Setup": 4}
    
    for idx, row in df.iterrows():
        score = 12  # base score
        
        # Transaction Amount
        amt = row["transaction_amount"]
        if amt > 8000:
            score += 25
        elif amt > 4000:
            score += 15
        elif amt > 1500:
            score += 8
        elif amt < 50:
            score += 3  # minor risk for micro-transactions (common card testing)
            
        # Previous Issues
        issues = row["previous_issues"]
        score += issues * 10
        
        # Failed Attempts
        attempts = row["failed_attempts"]
        score += attempts * 8
        
        # Delay Days
        delays = row["delay_days"]
        if delays > 14:
            score += 12
        elif delays > 7:
            score += 6
            
        # Unusual Activity
        if row["unusual_activity"] == "Yes":
            score += 25
            
        # Customer Age (slight risk for very young)
        age = row["customer_age"]
        if age < 22:
            score += 8
        elif age > 75:
            score += 4
            
        # Category Risk
        score += category_risk[row["category"]]
        
        # Add some random noise to represent real-world unobserved variables
        noise = np.random.normal(0, 3.5)
        score += noise
        
        # Clip score to valid range [0, 100]
        score = np.clip(score, 0, 100)
        scores[idx] = score
        
    df["risk_score"] = np.round(scores, 1)
    
    # Assign risk_level based on score
    # Low: 0-39, Medium: 40-69, High: 70-100
    risk_levels = []
    for s in df["risk_score"]:
        if s < 40:
            risk_levels.append("Low")
        elif s < 70:
            risk_levels.append("Medium")
        else:
            risk_levels.append("High")
            
    df["risk_level"] = risk_levels
    
    return df

def save_dataset(df, filepath):
    """Saves the generated dataset to the specified CSV file path."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")
