# Walkthrough — RiskGuard AI Redesign & Visual Alignment Fixes

We have completed the layout redesign of **RiskGuard AI**, resolved the Plotly visualization crash on the Dashboard page, and fixed the Dashboard KPI card heights.

All underlying machine learning models, database tables, and predictions remain completely functional and untouched.

---

## 🛠️ Changes & UI Visual Alignment Fixes

### 1. Dashboard KPI Card Sizing & Alignment
-   **Error Identified**: The "High Risk Cases" KPI card was taller than the other 4 cards because the supporting description text ("Requires manual review") wrapped onto two lines.
-   **Solution Applied**:
    *   Updated the `.kpi-card` CSS class in [`app.py`](app.py) to enforce a fixed height: `height: 140px;`.
    *   Reconfigured the card structure to use CSS Flexbox (`display: flex; flex-direction: column; justify-content: space-between;`).
    *   Wrapped the card's `kpi-value` (metric) and `kpi-desc` (supporting text) inside a wrapper `div` element.
    *   This forces the header (label and icon) to align at the top and the values/descriptions to align at the bottom.
-   All 5 KPI cards now share the exact same height, padding, borders, shadows, and top/bottom alignments regardless of description word-wrapping, delivering a perfectly aligned row.

### 2. Plotly `titlefont` Fix
-   Updated the Dashboard's **Risk Trend** chart layout axes in [`app.py`](app.py):
    *   **yaxis**: Replaced with `title=dict(text="Cases Audited", font=dict(size=9))`
    *   **yaxis2**: Replaced with `title=dict(text="Average Score (%)", font=dict(size=9))`
-   Preserved original font sizes, colors, and design layouts without styling degradation.

---

## 📂 Project Structure

```text
RiskGuard-AI/
│
├── app.py                      # Main Streamlit dashboard application
├── requirements.txt            # Application dependencies
├── README.md                   # System documentation
├── walkthrough.md              # Redesign and validation log
│
├── data/
│   └── risk_dataset.csv        # Synthetic demo dataset
│
├── models/
│   ├── risk_model.pkl          # Trained Scikit-Learn pipeline (Preprocessing + Classifier)
│   └── model_metrics.json      # Serialized performance indicators
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py      # Synthetic data generator
│   ├── model_training.py       # Model fit & scoring script
│   ├── prediction.py           # Classifier predictor wrapper
│   ├── risk_explanation.py     # Rule-based explaining engine
│   ├── recommendations.py      # Standard compliance action map
│   └── database_manager.py     # SQLite persistence manager
│
└── database/
    └── riskguard.db            # Local SQLite database
```

---

## 🧪 Verification & Validation Results

We executed the test suite [`test_app.py`](scratch/test_app.py) to confirm:
*   **Imports & Pipeline Loading**: Evaluated successfully.
*   **Predictive Model Accuracy**: Random Forest predictions mapping exactly as expected for Low Risk (18.1%), Medium Risk (47.4%), and High Risk (80.2%) case simulations.
*   **Database Writes**: Saved and retrieved test records from SQLite without data corruption.
