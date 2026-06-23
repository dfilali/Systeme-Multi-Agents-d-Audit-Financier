import os
import sys
from pathlib import Path

# Add backend directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from app.core.config import settings
from app.core.database import init_db, SessionLocal, Client, Transaction, RiskProfile
from app.services.data_generator import generate_mock_data
from app.services.ml_engine import ml_engine
from app.services.rag_engine import rag_engine
from app.services.sql_agent import sql_agent
from app.services.multi_agent import multi_agent_system

def main():
    print("=== STARTING AI DECISION INTELLIGENCE INTEGRATION TEST ===")
    
    # 1. Init Database
    print("\n[1/6] Initializing SQLite database...")
    init_db()
    db = SessionLocal()
    
    # 2. Populate Database
    print("\n[2/6] Seeding mock clients, transactions, and risk profiles...")
    client_count = db.query(Client).count()
    if client_count == 0:
        generate_mock_data(db, num_clients=20)
        client_count = db.query(Client).count()
    print(f"Database contains {client_count} clients in base.")
    
    # 3. Test Machine Learning Pipeline
    print("\n[3/6] Running ML pipeline (feature extraction + Random Forest training)...")
    metrics = ml_engine.train_model(db)
    print(f"ML Training Successful! Accuracy: {metrics['accuracy']:.2f}, F1-score: {metrics['f1_score']:.2f}")
    assert os.path.exists(settings.ML_MODEL_PATH), "Model artifact file missing!"
    assert os.path.exists(settings.ML_SCALER_PATH), "Scaler artifact file missing!"
    print("Model files generated successfully on disk.")
    
    # 4. Test RAG Engine
    print("\n[4/6] Querying RAG Compliance Index...")
    rag_results = rag_engine.search("ratio dette revenu maximum", top_k=1)
    print(f"RAG search matching: '{rag_results[0]['document']['filename']}' with score: {rag_results[0]['score'] * 100:.1f}%")
    print(f"Snippet text: {rag_results[0]['document']['text'][:150]}...")
    assert len(rag_results) > 0, "No RAG docs found!"
    
    # 5. Test SQL Agent (Text-to-SQL)
    print("\n[5/6] Testing Text-to-SQL translation agent...")
    question = "Quel est le revenu moyen des clients ?"
    sql_res = sql_agent.run_query(question)
    print(f"Question: '{question}'")
    print(f"SQL Translated: '{sql_res['sql']}'")
    print(f"Explanation:\n{sql_res['result']}")
    assert sql_res['success'] is True, "SQL translation failed!"
    
    # 6. Test Multi-Agent Audits
    print("\n[6/7] Invoking Multi-Agent deliberation audit...")
    first_client = db.query(Client).first()
    dummy_tx = {
        "amount": 250.0,
        "merchant": "Boutique en Ligne",
        "category": "shopping",
        "location": "Paris"
    }
    
    audit_res = multi_agent_system.audit_transaction(db, first_client.id, dummy_tx)
    print(f"Audited Client: {first_client.name} (FICO: {first_client.credit_score})")
    print(f"Candidate Tx: {dummy_tx['amount']} EUR")
    print(f"Final Decision: {audit_res['decision']}")
    print(f"G-Eval Evaluation Scores: Faithfulness={audit_res['evaluation']['faithfulness']}, Completeness={audit_res['evaluation']['completeness']}")
    print(f"Guardrail triggered override: {audit_res['guardrail_override']}")
    
    # 7. Test Evaluation Benchmark Suite
    print("\n[7/7] Executing decision benchmark suite (10 scenarios)...")
    from app.services.evaluation_engine import evaluation_engine
    bench_results = evaluation_engine.execute_benchmark(db)
    print(f"Benchmark completed successfully! Accuracy: {bench_results['accuracy']*100:.1f}%, Override Rate: {bench_results['override_rate']*100:.1f}%")
    assert "results" in bench_results, "Benchmark results missing!"
    assert len(bench_results["results"]) == 10, "Benchmark did not run all 10 cases!"
    
    db.close()
    print("=== ALL INTEGRATION TESTS PASSED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
