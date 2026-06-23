import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.core.database import Client, Transaction, RiskProfile

logger = get_logger("ml_engine")

class MLEngine:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = [
            "amount", "client_age", "client_income", "client_credit_score", 
            "client_dti", "client_missed_payments", "hour", "day_of_week", 
            "amount_to_avg_ratio", "is_night_tx", "is_out_of_city"
        ]
        self.load_model()

    def load_model(self) -> bool:
        """Loads model and scaler from disk if they exist."""
        try:
            if os.path.exists(settings.ML_MODEL_PATH) and os.path.exists(settings.ML_SCALER_PATH):
                self.model = joblib.load(settings.ML_MODEL_PATH)
                self.scaler = joblib.load(settings.ML_SCALER_PATH)
                logger.info("ML Model and Scaler loaded successfully.")
                return True
            else:
                logger.warning("ML Model or Scaler file not found. Need to train first.")
                return False
        except Exception as e:
            logger.error(f"Error loading ML model: {e}")
            return False

    def train_model(self, db: Session) -> Dict[str, Any]:
        """Queries historical data, processes features, trains the model, and saves it."""
        logger.info("Starting ML model training...")
        
        # 1. Fetch data
        transactions = db.query(Transaction).all()
        clients = db.query(Client).all()
        risk_profiles = db.query(RiskProfile).all()
        
        if len(transactions) == 0 or len(clients) == 0:
            raise ValueError("No database records found. Populate database first.")
            
        # Convert to DataFrames
        df_tx = pd.DataFrame([{
            "id": t.id,
            "client_id": t.client_id,
            "amount": t.amount,
            "merchant": t.merchant,
            "category": t.category,
            "timestamp": t.timestamp,
            "location": t.location,
            "is_fraud": t.is_fraud
        } for t in transactions])
        
        df_clients = pd.DataFrame([{
            "client_id": c.id,
            "client_age": c.age,
            "client_income": c.income,
            "client_credit_score": c.credit_score
        } for c in clients])
        
        df_risk = pd.DataFrame([{
            "client_id": r.client_id,
            "client_dti": r.debt_to_income,
            "client_missed_payments": r.missed_payments
        } for r in risk_profiles])
        
        # 2. Feature Engineering
        # Calculate client's average transaction amount
        avg_amounts = df_tx.groupby("client_id")["amount"].mean().reset_index()
        avg_amounts.columns = ["client_id", "avg_amount"]
        
        # Determine client's home city (modal location)
        home_cities = df_tx.groupby("client_id")["location"].agg(lambda x: x.value_counts().index[0]).reset_index()
        home_cities.columns = ["client_id", "home_city"]
        
        # Merge datasets
        df = df_tx.merge(df_clients, on="client_id")
        df = df.merge(df_risk, on="client_id")
        df = df.merge(avg_amounts, on="client_id")
        df = df.merge(home_cities, on="client_id")
        
        # Feature calculations
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["amount_to_avg_ratio"] = df["amount"] / (df["avg_amount"] + 1e-5)
        df["is_night_tx"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)
        df["is_out_of_city"] = (df["location"] != df["home_city"]).astype(int)
        
        # Split features and target
        X = df[self.feature_columns]
        y = df["is_fraud"]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Classifer (balanced class weight is crucial because of fraud imbalance)
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight="balanced")
        model.fit(X_scaled, y)
        
        # Save artifacts
        os.makedirs(os.path.dirname(settings.ML_MODEL_PATH), exist_ok=True)
        joblib.dump(model, settings.ML_MODEL_PATH)
        joblib.dump(scaler, settings.ML_SCALER_PATH)
        
        self.model = model
        self.scaler = scaler
        
        # Compute performance stats on training set (for tracking/metrics)
        preds = model.predict(X_scaled)
        fraud_ratio = float(y.mean())
        accuracy = float((preds == y).mean())
        
        # Count true positives, false positives, etc.
        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        
        # Update cache in SQLite for testing/dashboard convenience
        # We can store these predictions in transactions table
        probs = model.predict_proba(X_scaled)[:, 1]
        for idx, row in df.iterrows():
            tx_id = row["id"]
            db.query(Transaction).filter(Transaction.id == tx_id).update({
                "ml_fraud_probability": float(probs[idx])
            })
        db.commit()

        metrics = {
            "num_samples": len(df),
            "fraud_ratio": fraud_ratio,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
        }
        logger.info(f"ML Model training completed successfully. Metrics: {metrics}")
        return metrics

    def predict_fraud(self, tx_data: Dict[str, Any], client_data: Dict[str, Any], risk_data: Dict[str, Any], avg_amount: float, home_city: str) -> float:
        """Runs real-time inference on a single transaction."""
        if self.model is None or self.scaler is None:
            # Fallback heuristic if ML model is not trained yet
            return self._heuristic_fallback(tx_data, client_data, risk_data, avg_amount, home_city)
            
        try:
            # Extract features
            timestamp = pd.to_datetime(tx_data.get("timestamp", datetime.utcnow()))
            hour = timestamp.hour
            day_of_week = timestamp.dayofweek
            amount = float(tx_data.get("amount", 0.0))
            
            amount_ratio = amount / (avg_amount + 1e-5)
            is_night = int(hour >= 23 or hour <= 5)
            is_out_of_city = int(tx_data.get("location") != home_city)
            
            features = pd.DataFrame([{
                "amount": amount,
                "client_age": float(client_data.get("age", 40)),
                "client_income": float(client_data.get("income", 50000.0)),
                "client_credit_score": float(client_data.get("credit_score", 650)),
                "client_dti": float(risk_data.get("debt_to_income", 0.3)),
                "client_missed_payments": float(risk_data.get("missed_payments", 0)),
                "hour": hour,
                "day_of_week": day_of_week,
                "amount_to_avg_ratio": amount_ratio,
                "is_night_tx": is_night,
                "is_out_of_city": is_out_of_city
            }])
            
            # Reorder cols to match feature_columns exactly
            features = features[self.feature_columns]
            
            # Scale & predict
            features_scaled = self.scaler.transform(features)
            prob = self.model.predict_proba(features_scaled)[0, 1]
            return float(prob)
            
        except Exception as e:
            logger.error(f"Error during ML inference: {e}. Falling back to heuristic.")
            return self._heuristic_fallback(tx_data, client_data, risk_data, avg_amount, home_city)

    def _heuristic_fallback(self, tx_data: Dict[str, Any], client_data: Dict[str, Any], risk_data: Dict[str, Any], avg_amount: float, home_city: str) -> float:
        """Heuristic risk model for fallback use cases."""
        score = 0.0
        amount = float(tx_data.get("amount", 0.0))
        
        # High amount rule
        if avg_amount > 0 and amount > avg_amount * 8:
            score += 0.4
        elif avg_amount > 0 and amount > avg_amount * 4:
            score += 0.2
            
        # Location rule
        if tx_data.get("location") != home_city:
            score += 0.2
            
        # Night rule
        timestamp = pd.to_datetime(tx_data.get("timestamp", datetime.utcnow()))
        if timestamp.hour >= 23 or timestamp.hour <= 5:
            score += 0.2
            
        # Risk profiles factors
        if risk_data.get("missed_payments", 0) > 3:
            score += 0.1
        if client_data.get("credit_score", 650) < 550:
            score += 0.1
            
        return min(1.0, score)

ml_engine = MLEngine()
