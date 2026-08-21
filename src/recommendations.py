def get_recommendation(risk_level):
    """
    Returns the standard action recommendation based on the predicted risk level.
    """
    recommendations = {
        "Low": "No immediate action required. Continue normal processing.",
        "Medium": "Additional verification is recommended before proceeding.",
        "High": "Immediate manual review is required. Flag this case for further investigation."
    }
    
    # Strip any extra trailing " Risk" to handle both "Low" and "Low Risk" format
    clean_level = risk_level.replace(" Risk", "").strip()
    return recommendations.get(clean_level, "Manual review is recommended. Review case notes.")
