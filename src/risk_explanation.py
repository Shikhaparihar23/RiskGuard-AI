def explain_risk(input_data):
    """
    Generates a list of risk factors based on user input features.
    
    Parameters:
        input_data (dict): Dictionary containing the input fields:
            - transaction_amount (float)
            - category (str)
            - previous_issues (int)
            - failed_attempts (int)
            - delay_days (int)
            - unusual_activity (str)
            - customer_age (int)
            
    Returns:
        list of dict: List of dicts, each with keys 'factor' (str) and 'severity' (str: 'High', 'Medium', 'Low')
    """
    factors = []
    
    # 1. Transaction Amount
    amt = float(input_data.get("transaction_amount", 0.0))
    if amt > 8000.0:
        factors.append({
            "factor": f"High Transaction Amount: ${amt:,.2f} exceeds standard risk threshold ($4,000.00).",
            "severity": "High"
        })
    elif amt > 2000.0:
        factors.append({
            "factor": f"Elevated Transaction Amount: ${amt:,.2f} is higher than average customer profiles.",
            "severity": "Medium"
        })
    elif amt < 50.0 and amt > 0.0:
        factors.append({
            "factor": f"Micro-transaction Activity: ${amt:,.2f} is extremely small, indicative of potential card testing behavior.",
            "severity": "Low"
        })
        
    # 2. Previous Issues
    issues = int(input_data.get("previous_issues", 0))
    if issues >= 3:
        factors.append({
            "factor": f"Critical Historical Risk: Account has a history of {issues} incidents/chargebacks.",
            "severity": "High"
        })
    elif issues > 0:
        factors.append({
            "factor": f"Prior Incidents Flagged: Account has {issues} recorded issues in the past.",
            "severity": "Medium"
        })
        
    # 3. Failed Attempts
    attempts = int(input_data.get("failed_attempts", 0))
    if attempts >= 3:
        factors.append({
            "factor": f"Persistent Failures: {attempts} consecutive authentication or transactional failures.",
            "severity": "High"
        })
    elif attempts > 0:
        factors.append({
            "factor": f"Failed Security Challenges: {attempts} failed verification attempt(s).",
            "severity": "Medium"
        })
        
    # 4. Delay Days
    delays = int(input_data.get("delay_days", 0))
    if delays > 14:
        factors.append({
            "factor": f"Severe Time Delay: Action is delayed by {delays} days since creation, suggesting potential dispute or latency issues.",
            "severity": "High"
        })
    elif delays > 7:
        factors.append({
            "factor": f"Moderate Transaction Delay: Delay of {delays} days exceeds standard settlement times.",
            "severity": "Medium"
        })
        
    # 5. Unusual Activity
    unusual = input_data.get("unusual_activity", "No")
    if unusual == "Yes":
        factors.append({
            "factor": "Anomalous Behavior Flagged: Session markers indicate access from an unusual device, location, or hour.",
            "severity": "High"
        })
        
    # 6. Customer Age
    age = int(input_data.get("customer_age", 30))
    if age < 21:
        factors.append({
            "factor": f"Young Customer Age Profile: Age is {age} (statistically higher risk for account opening validation).",
            "severity": "Low"
        })
    elif age > 75:
        factors.append({
            "factor": f"Senior Customer Age Profile: Age is {age} (susceptible demographics are targeted for social engineering).",
            "severity": "Low"
        })
        
    # 7. Category Specifics
    cat = input_data.get("category", "")
    if cat == "Withdrawal":
        factors.append({
            "factor": "Instant Settlement Request: Withdrawals present a high risk of immediate irreversible payout loss.",
            "severity": "Medium"
        })
    elif cat == "Transfer":
        factors.append({
            "factor": "External Funds Transfer: External routing facilitates quicker redirection of stolen funds.",
            "severity": "Medium"
        })
        
    return factors
