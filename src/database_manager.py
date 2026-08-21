import sqlite3
import os
import json
import random
from datetime import datetime, timedelta

class DatabaseManager:
    """
    Manages SQLite database storage for RiskGuard AI assessments.
    Initializes database tables and pre-populates the database
    with mock records if empty to ensure the dashboard starts with data.
    """
    def __init__(self, db_path=None):
        if db_path is None:
            # Place database in database/riskguard.db relative to root
            self.db_path = os.path.abspath(
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "riskguard.db")
            )
        else:
            self.db_path = os.path.abspath(db_path)
            
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.initialize_database()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_database(self):
        with self.get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    transaction_amount REAL NOT NULL,
                    category TEXT NOT NULL,
                    previous_issues INTEGER NOT NULL,
                    failed_attempts INTEGER NOT NULL,
                    delay_days INTEGER NOT NULL,
                    unusual_activity TEXT NOT NULL,
                    customer_age INTEGER NOT NULL,
                    additional_notes TEXT,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    risk_factors TEXT NOT NULL
                )
            """)
            conn.commit()

        # Check if database is empty. If so, pre-populate.
        if self.get_total_cases_count() == 0:
            print("Database is empty. Pre-populating with mock records...")
            self.prepopulate_database()

    def get_total_cases_count(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM assessments")
            return cursor.fetchone()[0]

    def prepopulate_database(self):
        # Import prediction functions locally to avoid circular imports
        from src.prediction import predict_case
        from src.recommendations import get_recommendation
        from src.risk_explanation import explain_risk

        categories = ["Transfer", "Payment", "Withdrawal", "Account Setup", "Refund"]
        notes_options = [
            "Routine transaction monitoring.",
            "High value transaction requested via web portal.",
            "Standard account setup validation.",
            "Customer initiated withdrawal from new device.",
            "Refund request processed for disputed order.",
            "Routine system check.",
            "Flagged due to unusual device session parameters.",
            "Secondary review of account modifications.",
            "Customer verification completed via SMS verification.",
        ]
        
        now = datetime.now()
        
        # Let's generate 15 diverse assessments across the last 7 days
        for i in range(15):
            case_id = f"CASE-{1001 + i}"
            
            # Stagger timestamps across the last week
            delta = timedelta(
                days=random.randint(0, 6),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            time_stamp = (now - delta).strftime('%Y-%m-%d %H:%M:%S')
            
            # Segment risk categories to create a realistic distribution
            if i % 3 == 0:  # Risky / High
                amt = random.uniform(6000.0, 14000.0)
                category = random.choice(["Withdrawal", "Transfer"])
                issues = random.randint(2, 5)
                attempts = random.randint(3, 5)
                delays = random.randint(10, 28)
                unusual = "Yes"
                age = random.choice([19, 20, 76, 82, 35])
                notes = "Alert: High transaction velocity combined with authentication failures."
            elif i % 3 == 1:  # Medium
                amt = random.uniform(1200.0, 5000.0)
                category = random.choice(categories)
                issues = random.randint(0, 2)
                attempts = random.randint(1, 3)
                delays = random.randint(5, 12)
                unusual = random.choice(["Yes", "No"])
                age = random.randint(22, 70)
                notes = random.choice(notes_options)
            else:  # Low
                amt = random.uniform(15.0, 950.0)
                category = random.choice(["Payment", "Account Setup", "Refund"])
                issues = 0
                attempts = 0
                delays = random.randint(0, 4)
                unusual = "No"
                age = random.randint(25, 65)
                notes = "Low risk standard operational validation. Auto-pass candidate."

            input_data = {
                "transaction_amount": round(amt, 2),
                "category": category,
                "previous_issues": issues,
                "failed_attempts": attempts,
                "delay_days": delays,
                "unusual_activity": unusual,
                "customer_age": age
            }
            
            # Predict scores using the classifier
            pred = predict_case(input_data)
            rec = get_recommendation(pred["risk_level"])
            factors = explain_risk(input_data)
            
            self.save_assessment(
                case_id=case_id,
                timestamp=time_stamp,
                input_data=input_data,
                notes=notes,
                prediction=pred,
                recommendation=rec,
                factors=factors
            )

    def save_assessment(self, case_id, timestamp, input_data, notes, prediction, recommendation, factors):
        """Saves a new risk assessment to the database."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO assessments (
                    case_id, timestamp, transaction_amount, category, 
                    previous_issues, failed_attempts, delay_days, unusual_activity, 
                    customer_age, additional_notes, risk_score, risk_level, 
                    recommended_action, risk_factors
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                case_id,
                timestamp,
                input_data["transaction_amount"],
                input_data["category"],
                input_data["previous_issues"],
                input_data["failed_attempts"],
                input_data["delay_days"],
                input_data["unusual_activity"],
                input_data["customer_age"],
                notes,
                prediction["risk_score"],
                prediction["risk_level"],
                recommendation,
                json.dumps(factors)
            ))
            conn.commit()

    def get_case_by_id(self, case_id):
        """Fetches a single assessment record by its case ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM assessments WHERE case_id = ?", (case_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
            return None

    def get_assessments(self, search_text=None, risk_level="All", category="All", sort_by="timestamp_desc"):
        """Queries assessments from the database with search and filtering options."""
        query = "SELECT * FROM assessments WHERE 1=1"
        params = []
        
        if search_text:
            query += " AND (case_id LIKE ? OR additional_notes LIKE ?)"
            params.extend([f"%{search_text}%", f"%{search_text}%"])
            
        if risk_level != "All":
            query += " AND risk_level = ?"
            params.append(risk_level)
            
        if category != "All":
            query += " AND category = ?"
            params.append(category)
            
        # Order by mapping
        order_map = {
            "timestamp_desc": "ORDER BY timestamp DESC",
            "timestamp_asc": "ORDER BY timestamp ASC",
            "score_desc": "ORDER BY risk_score DESC",
            "score_asc": "ORDER BY risk_score ASC",
            "amount_desc": "ORDER BY transaction_amount DESC",
            "amount_asc": "ORDER BY transaction_amount ASC"
        }
        
        query += " " + order_map.get(sort_by, "ORDER BY timestamp DESC")
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
