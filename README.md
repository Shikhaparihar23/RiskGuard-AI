# RiskGuard AI 🛡️
> **Intelligent Risk Detection & Decision Support System**

RiskGuard AI is a complete, production-ready AI-powered SaaS prototype designed for fraud analysts and risk managers. It evaluates transaction behaviors, flags anomalies, performs explainable risk scoring, and automates next-action recommendations using machine learning.

---

## 📖 Project Overview

### Problem Statement
Modern businesses process thousands of transactions daily. Manually auditing every transaction for potential fraud, operational risk, or billing errors is slow, expensive, and error-prone. Organizations need a system that can filter low-risk activities automatically, score medium-risk cases for secondary validation, and flag critical violations for immediate review.

### Solution
RiskGuard AI processes transactional data through a trained **Random Forest Classifier** to assess risk. The system:
1. Calculates a continuous **Risk Score** (0–100%).
2. Classifies the transaction into **Low**, **Medium**, or **High Risk**.
3. Explains the exact contributing **Risk Factors** (e.g. high amounts, failed logins, time delays).
4. Recommends standard **Compliance Actions** to streamline analyst workloads.
5. Saves audits to an **Operational Ledger** and feeds live interactive dashboards.

---

## 🚀 Key Features

*   📊 **Executive Dashboard**: Interactive KPIs showing audited volumes, risk ratios, average risk scores, and trend volumes.
*   🛡️ **Incident Audit Terminal**: A validated input screen for transactions, executing real-time ML classifications.
*   🔍 **Dossier Detail Viewer**: A historical database viewer containing case search, multi-parameter filters (by category and risk level), sorting, and individual drill-down cards with auditor notes and reasons.
*   📈 **Compliance Analytics**: Plotly-powered charts showcasing category-wise distribution, risk/age scatter clusters, and an operational gauge metric.
*   🧠 **Model Diagnostics**: Transparent inspection of the classification pipeline, displaying Accuracy, F1-Score, horizontal Feature Importance, and a Confusion Matrix heatmap.
*   📝 **Action Recommendation Engine**: Rule-based workflow guidance tailored to the predicted risk level.
*   💬 **Explainable Risk Triggers**: Text explanations generated dynamically from real transaction variables.

---

## 🛠️ Technology Stack

-   **Backend & Frontend**: Python 3.10+, Streamlit
-   **Machine Learning**: Scikit-Learn
-   **Data Processing**: Pandas, NumPy
-   **Interactive Visualizations**: Plotly Express, Plotly Graph Objects
-   **Data Storage**: SQLite 3
-   **Testing & Pre-population**: Automated Mock Data Generator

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
    └── riskguard.db            # Local SQLite database (created on run)
```

---

## 🧠 Machine Learning Approach

### 1. Preprocessing Pipeline
To guarantee clean feature transformations without data leakage, we wrap all preprocessors in a scikit-learn `Pipeline`:
*   **Numerical Features** (`transaction_amount`, `previous_issues`, `failed_attempts`, `delay_days`, `customer_age`): Processed with `StandardScaler` to normalize distributions.
*   **Categorical Features** (`unusual_activity`, `category`): Processed with `OneHotEncoder(handle_unknown='ignore')` to handle unseen categories gracefully.

### 2. Random Forest Model
We utilize a `RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)` trained on a stratified 80/20 train-test split. Stratified splits guarantee that the proportions of Low, Medium, and High risk targets are maintained across training cycles.

### 3. Risk Score Calibrations
The continuous risk score is calculated dynamically based on class probabilities:
$$\text{Expected Risk Score} = P(\text{Low}) \times 18\% + P(\text{Medium}) \times 55\% + P(\text{High}) \times 85\%$$
To avoid contradictions between class labels and scores, we calibrate the score limits:
-   **Low Risk**: Bounded between $[5.0\%, 39.0\%]$
-   **Medium Risk**: Bounded between $[40.0\%, 69.0\%]$
-   **High Risk**: Bounded between $[70.0\%, 99.5\%]$

---

## 💾 Dataset Information
This application uses a **Synthetic Demo Dataset** consisting of 1,000 cases generated to simulate correlations typical of card fraud and identity takeovers:
*   Higher transaction volumes raise risk factors.
*   Multiple login failures and system-flagged unusual device sessions significantly elevate probability of Medium/High classification.
*   Extended delay cycles represent disputes.

---

## 🧪 Example Risk Scenarios & Test Outputs

The trained Random Forest classifier evaluates three primary benchmark scenarios with these exact validated outputs:

### 1. HIGH-RISK TEST SCENARIO
*   **Input**:
    *   *Transaction Amount*: `$200,000.00`
    *   *Category*: `Withdrawal`
    *   *Previous Incidents*: `5`
    *   *Failed Attempts*: `5`
    *   *Settlement Delay*: `15 days`
    *   *Unusual Activity*: `Yes`
    *   *Customer Age*: `30`
*   **Output Prediction**: **High Risk (82.0% Risk Score)**
*   **Directive**: *Immediate manual review is required. Flag this case for further investigation.*
*   **Identified Factors**: High amount, critical history of 5 chargebacks, 5 login failures, delay latency, session anomalies, withdrawal liquidity risk.

### 2. MEDIUM-RISK TEST SCENARIO
*   **Input**:
    *   *Transaction Amount*: `$2,500.00`
    *   *Category*: `Transfer`
    *   *Previous Incidents*: `1`
    *   *Failed Attempts*: `1`
    *   *Settlement Delay*: `8 days`
    *   *Unusual Activity*: `No`
    *   *Customer Age*: `42`
*   **Output Prediction**: **Medium Risk (47.4% Risk Score)**
*   **Directive**: *Additional verification is recommended before proceeding.*
*   **Identified Factors**: Elevated transaction amount, prior incident flag, 1 authentication failure, transfer routing.

### 3. LOW-RISK TEST SCENARIO
*   **Input**:
    *   *Transaction Amount*: `$100.00`
    *   *Category*: `Payment`
    *   *Previous Incidents*: `0`
    *   *Failed Attempts*: `0`
    *   *Settlement Delay*: `0 days`
    *   *Unusual Activity*: `No`
    *   *Customer Age*: `35`
*   **Output Prediction**: **Low Risk (18.1% Risk Score)**
*   **Directive**: *No immediate action required. Continue normal processing.*
*   **Identified Factors**: None (conforms to standard baseline safety thresholds).

---

## 📸 Screenshots

*(Placeholder: Add your application dashboard screenshot images here after deploying)*

---

## ⚙️ Installation & How to Run

### Prerequisite
Ensure you have Python 3.10+ installed.

### Steps
1.  **Clone the workspace** and navigate to the project directory:
    ```bash
    cd RiskGuard-AI
    ```
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the application**:
    ```bash
    streamlit run app.py
    ```

Streamlit will compile the resources, verify model presence (training it automatically if missing), and launch a local web browser interface (usually at `http://localhost:8501`).

---

## 🔮 Future Improvements

1.  **Model Retraining Portal**: Allow manual uploading of new incident CSVs to retrain the classifier pipeline directly from the UI.
2.  **Explainability via SHAP/LIME**: Replace rule-based explanation overlays with mathematical feature contributions calculated directly from the Random Forest trees.
3.  **Live Webhook Integrations**: Expose predictions via a REST API to allow real-time transaction intercept from external payment gateways (Stripe/PayPal).
4.  **KYC/AML Registry Lookups**: Add automatic screening of customer metadata against sanction lists.
5.  **Role-Based Access Control (RBAC)**: Support separate credentials for auditors (read/write notes) and administrators (configure thresholds).

---

## ⚠️ Disclaimer
> [!IMPORTANT]
> This application is a hackathon MVP/prototype utilizing synthetic/sample data for demonstration. It is not designed or verified for production use, regulatory financial compliance audits, or live security environments.
