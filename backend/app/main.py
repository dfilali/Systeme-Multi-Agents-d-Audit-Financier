import os
import time
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional

from backend.app.core.config import settings
from backend.app.core.database import init_db, get_db, Client, Transaction, RiskProfile
from backend.app.core.logging import get_logger
from backend.app.core.metrics import metrics_tracker, timer
from backend.app.services.data_generator import generate_mock_data
from backend.app.services.ml_engine import ml_engine
from backend.app.services.sql_agent import sql_agent
from backend.app.services.rag_engine import rag_engine
from backend.app.services.multi_agent import multi_agent_system
from backend.app.api.schemas.models import DecisionRequest, QueryRequest, RAGSearchRequest, TrainingResponse

logger = get_logger("main")

app = FastAPI(
    title=settings.APP_NAME,
    description="Backend API for AI Decision Intelligence System",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Request latency middleware
@app.middleware("http")
async def add_process_time_header(request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    
    # Record endpoint metrics
    route_path = request.url.path
    if route_path.startswith("/api/v1"):
        metrics_tracker.record_latency(f"endpoint:{route_path}", process_time)
        metrics_tracker.increment_counter(f"endpoint:{route_path}")
        
    return response

# Bootstrap database and services on startup
@app.on_event("startup")
def startup_event():
    logger.info("Initializing database...")
    init_db()
    
    # Generate mock data if empty
    db = next(get_db())
    try:
        if db.query(Client).count() == 0:
            generate_mock_data(db, num_clients=100)  # Seed 100 clients for quick startup, can scale up
            db.commit()
            
        # Automatically train ML model if not already saved
        if not ml_engine.load_model():
            logger.info("Auto-training ML model on startup...")
            ml_engine.train_model(db)
    except Exception as e:
        logger.error(f"Error during startup seeding/training: {e}")
    finally:
        db.close()

# --- API ENDPOINTS ---

@app.get("/api/v1/clients", tags=["Clients"])
def list_clients(
    skip: int = 0, 
    limit: int = 20, 
    search: Optional[str] = None, 
    db: Session = Depends(get_db)
):
    """Retrieves all clients, optionally filtered by name."""
    with timer("db_read_clients"):
        query = db.query(Client)
        if search:
            query = query.filter(Client.name.ilike(f"%{search}%"))
        clients = query.offset(skip).limit(limit).all()
        
        # Enrich with risk rating
        result = []
        for c in clients:
            result.append({
                "id": c.id,
                "name": c.name,
                "email": c.email,
                "age": c.age,
                "income": c.income,
                "credit_score": c.credit_score,
                "risk_rating": c.risk_profile.risk_rating if c.risk_profile else "Unknown"
            })
        return result

@app.get("/api/v1/clients/{client_id}", tags=["Clients"])
def get_client_details(client_id: int, db: Session = Depends(get_db)):
    """Retrieves full information for a single client (profile, risk status, transactions)."""
    with timer("db_read_client_detail"):
        client = db.query(Client).filter(Client.id == client_id).first()
        if not client:
            raise HTTPException(status_code=404, detail="Client non trouvé")
            
        transactions = db.query(Transaction).filter(Transaction.client_id == client_id).order_by(Transaction.timestamp.desc()).all()
        
        return {
            "id": client.id,
            "name": client.name,
            "email": client.email,
            "age": client.age,
            "income": client.income,
            "credit_score": client.credit_score,
            "risk_profile": {
                "risk_rating": client.risk_profile.risk_rating if client.risk_profile else "Unknown",
                "debt_to_income": client.risk_profile.debt_to_income if client.risk_profile else 0.0,
                "missed_payments": client.risk_profile.missed_payments if client.risk_profile else 0,
                "last_assessment": client.risk_profile.last_assessment if client.risk_profile else None
            },
            "transactions": [
                {
                    "id": t.id,
                    "amount": t.amount,
                    "merchant": t.merchant,
                    "category": t.category,
                    "timestamp": t.timestamp,
                    "location": t.location,
                    "is_fraud": t.is_fraud,
                    "ml_fraud_probability": t.ml_fraud_probability
                }
                for t in transactions
            ]
        }

@app.post("/api/v1/ml/train", response_model=TrainingResponse, tags=["Machine Learning"])
def train_ml_model(db: Session = Depends(get_db)):
    """Retrains the Fraud classification model and updates cache values."""
    with timer("ml_training"):
        try:
            metrics = ml_engine.train_model(db)
            return {"success": True, "metrics": metrics}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/decisions/audit", tags=["Agents Decision"])
def audit_transaction(request: DecisionRequest, db: Session = Depends(get_db)):
    """Runs the multi-agent reasoning trace on a transaction."""
    with timer("agent_audit_flow"):
        try:
            tx_dict = request.transaction.dict()
            result = multi_agent_system.audit_transaction(
                db=db,
                client_id=request.client_id,
                transaction_details=tx_dict
            )
            return result
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            logger.error(f"Error auditing transaction: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/analytics/query", tags=["Text-to-SQL Agent"])
def run_sql_query(request: QueryRequest):
    """Answers database analytical queries using SQL translation."""
    with timer("sql_agent_query"):
        result = sql_agent.run_query(request.query)
        if not result.get("success", False):
            raise HTTPException(status_code=400, detail=result.get("error", "Échec de l'exécution de l'agent"))
        return result

@app.post("/api/v1/policies/search", tags=["RAG Policy Search"])
def search_policies(request: RAGSearchRequest):
    """Searches compliance guidelines using semantic vectors."""
    with timer("rag_similarity_search"):
        results = rag_engine.search(request.query)
        return [
            {
                "text": r["document"]["text"],
                "filename": r["document"]["filename"],
                "score": r["score"]
            }
            for r in results
        ]

from backend.app.services.evaluation_engine import evaluation_engine

@app.post("/api/v1/evaluation/benchmark", tags=["System Evaluation"])
def run_benchmark(db: Session = Depends(get_db)):
    """Runs the 10 pre-configured evaluation benchmark cases and returns accuracy and G-Eval metrics."""
    with timer("system_benchmark_run"):
        try:
            results = evaluation_engine.execute_benchmark(db)
            return results
        except Exception as e:
            logger.error(f"Error running benchmark: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/metrics", tags=["System Performance"])
def get_performance_metrics():
    """Returns timing and latency performance statistics for the system."""
    return metrics_tracker.get_summary()

# --- FRONTEND ROUTING ---

# Ensure static files directory exists
os.makedirs(settings.BASE_DIR / "app" / "static", exist_ok=True)

# Try mounting static files, catch error if directory is currently empty
try:
    app.mount("/static", StaticFiles(directory=str(settings.BASE_DIR / "app" / "static")), name="static")
except Exception as e:
    logger.warning(f"Failed to mount static directory: {e}")

@app.get("/")
def read_root():
    """Serves the main SPA index page."""
    index_path = settings.BASE_DIR / "app" / "static" / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    else:
        return {"status": "running", "message": "FastAPI is active. Put your dashboard files in app/static/"}
