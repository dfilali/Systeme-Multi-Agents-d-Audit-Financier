from datetime import datetime
from typing import Dict, Any, List
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.database import Client, Transaction, RiskProfile
from backend.app.core.logging import get_logger
from backend.app.services.ml_engine import ml_engine
from backend.app.services.rag_engine import rag_engine
from backend.app.services.llm_provider import get_llm_model, SimulatedChatLLM
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger("multi_agent")

class MultiAgentSystem:
    def __init__(self):
        self.logger = logger

    def audit_transaction(self, db: Session, client_id: int, transaction_details: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the full multi-agent audit flow for a given client and a candidate transaction.
        Returns a trace of each agent's analysis and the final decision.
        """
        self.logger.info(f"Running multi-agent audit for client {client_id} on transaction amount {transaction_details.get('amount')}")
        
        # 1. Fetch data from DB
        client = db.query(Client).filter(Client.id == client_id).first()
        if not client:
            raise ValueError(f"Client {client_id} not found.")
            
        risk_profile = db.query(RiskProfile).filter(RiskProfile.client_id == client_id).first()
        if not risk_profile:
            raise ValueError(f"Risk profile not found for client {client_id}.")
            
        # Get historical average amount for ML features
        txs = db.query(Transaction).filter(Transaction.client_id == client_id).all()
        avg_amount = float(np.mean([t.amount for t in txs])) if txs else 50.0
        
        # Home city (most common transaction location)
        locations = [t.location for t in txs if t.location]
        home_city = max(set(locations), key=locations.count) if locations else "Paris"
        
        # Format structures for agents
        client_data = {
            "id": client.id,
            "name": client.name,
            "email": client.email,
            "age": client.age,
            "income": client.income,
            "credit_score": client.credit_score
        }
        
        risk_data = {
            "risk_rating": risk_profile.risk_rating,
            "debt_to_income": risk_profile.debt_to_income,
            "missed_payments": risk_profile.missed_payments
        }
        
        # Add temporary date/location if not present in input details
        tx_data = {
            "amount": float(transaction_details.get("amount", 100.0)),
            "merchant": transaction_details.get("merchant", "Inconnu"),
            "category": transaction_details.get("category", "shopping"),
            "location": transaction_details.get("location", home_city),
            "timestamp": transaction_details.get("timestamp", datetime.utcnow().isoformat())
        }

        # 2. RUN AGENTS (Sequential reasoning loop)
        agent_trace = []
        
        # --- AGENT 1: FraudAgent ---
        fraud_prob = ml_engine.predict_fraud(tx_data, client_data, risk_data, avg_amount, home_city)
        fraud_report = self._run_fraud_agent(client_data, tx_data, fraud_prob, avg_amount, home_city)
        agent_trace.append({
            "agent": "FraudAgent",
            "role": "Analyste Anti-Fraude",
            "status": "Analyse comportementale et Machine Learning",
            "content": fraud_report,
            "metrics": {"fraud_probability": fraud_prob}
        })
        
        # --- AGENT 2: RiskAgent ---
        risk_report = self._run_risk_agent(client_data, risk_data, tx_data)
        agent_trace.append({
            "agent": "RiskAgent",
            "role": "Analyste de Risques Financiers",
            "status": "Évaluation de la solvabilité et défaut",
            "content": risk_report,
            "metrics": {
                "credit_score": client.credit_score,
                "dti": risk_profile.debt_to_income,
                "missed_payments": risk_profile.missed_payments
            }
        })
        
        # --- AGENT 3: ComplianceAgent ---
        compliance_res = rag_engine.verify_compliance(client_data, risk_data, tx_data)
        agent_trace.append({
            "agent": "ComplianceAgent",
            "role": "Officier de Conformité",
            "status": "Audit réglementaire croisé via RAG",
            "content": compliance_res["report"],
            "metrics": {
                "is_compliant": compliance_res["is_compliant"],
                "retrieved_policies_count": len(compliance_res["retrieved_policies"])
            }
        })
        
        # --- AGENT 4: DecisionAgent (Orchestrator) ---
        decision_report, final_verdict = self._run_decision_agent(
            client_data=client_data,
            tx_data=tx_data,
            fraud_report=fraud_report,
            risk_report=risk_report,
            compliance_report=compliance_res["report"]
        )
        
        # 3. Apply safety guardrails and G-Eval evaluation (Lazy import to avoid circular dependency)
        from backend.app.services.evaluation_engine import evaluation_engine
        
        final_verdict_post_guardrail, override_explanation = evaluation_engine.apply_guardrails(
            client_data=client_data,
            risk_data=risk_data,
            tx_data=tx_data,
            ml_fraud_prob=fraud_prob,
            proposed_verdict=final_verdict
        )
        
        # If guardrails triggered an override, append it to the DecisionAgent report content
        if override_explanation:
            decision_report += f"\n\n---\n⚠️ **{override_explanation}**"
            final_verdict = final_verdict_post_guardrail
            
        agent_trace.append({
            "agent": "DecisionAgent",
            "role": "Comité de Crédit / Décision",
            "status": "Synthèse et délibération finale",
            "content": decision_report,
            "metrics": {
                "decision": final_verdict,
                "guardrail_override": bool(override_explanation)
            }
        })
        
        # Calculate decision evaluation metrics (G-Eval)
        eval_scores = evaluation_engine.evaluate_decision_g_eval(
            client_data=client_data,
            risk_data=risk_data,
            tx_data=tx_data,
            agent_trace=agent_trace[:-1], # pass traces of specialists
            final_decision=final_verdict
        )
        
        return {
            "client_id": client_id,
            "transaction": tx_data,
            "decision": final_verdict,
            "timestamp": datetime.utcnow().isoformat(),
            "trace": agent_trace,
            "evaluation": eval_scores,
            "guardrail_override": bool(override_explanation),
            "override_reason": override_explanation
        }

    def _run_fraud_agent(self, client_data: Dict[str, Any], tx_data: Dict[str, Any], fraud_prob: float, avg_amount: float, home_city: str) -> str:
        """Executes the Fraud Agent logic."""
        llm = get_llm_model()
        if isinstance(llm, SimulatedChatLLM):
            # Simulation response
            return llm.invoke([SystemMessage(content="FraudAgent Mode"), HumanMessage(content=f"client_id {client_data['id']}")]).content
            
        prompt = f"""
Vous êtes un Agent Anti-Fraude (FraudAgent). Votre travail consiste à inspecter la transaction candidate par rapport à l'historique et aux prédictions de ML.

CONTEXTE CLIENT :
- Nom : {client_data['name']}
- Revenu Annuel : {client_data['income']} €
- Ville de résidence (estimée) : {home_city}
- Montant transactionnel moyen : {avg_amount:.2f} €

TRANSACTION À AUDITER :
- Montant : {tx_data['amount']} € (soit {tx_data['amount']/avg_amount:.1f} fois le panier moyen habituel)
- Commerçant : {tx_data['merchant']}
- Catégorie : {tx_data['category']}
- Ville de transaction : {tx_data['location']}
- Date/Heure : {tx_data['timestamp']}

PRÉDICTION DE MACHINE LEARNING :
- Probabilité de fraude (Modèle Random Forest) : {fraud_prob * 100:.2f}%

Rédigez un rapport concis en français contenant :
1. L'analyse des anomalies (Montant anormal, heure inhabituelle nocturne, distance géographique par rapport à la résidence).
2. Le verdict sur le score Machine Learning.
3. Votre conclusion : 'Validé d'un point de vue fraude' ou 'Signalement de comportement suspect'.
"""
        return llm.invoke([
            SystemMessage(content="Vous êtes un agent anti-fraude d'élite."),
            HumanMessage(content=prompt)
        ]).content

    def _run_risk_agent(self, client_data: Dict[str, Any], risk_data: Dict[str, Any], tx_data: Dict[str, Any]) -> str:
        """Executes the Risk Agent logic."""
        llm = get_llm_model()
        if isinstance(llm, SimulatedChatLLM):
            return llm.invoke([SystemMessage(content="RiskAgent Mode"), HumanMessage(content=f"client_id {client_data['id']}")]).content
            
        prompt = f"""
Vous êtes un Analyste de Risque Financier (RiskAgent). Votre rôle est d'analyser la solvabilité du client pour cette opération.

DONNÉES DU COMPTE CLIENT :
- Nom : {client_data['name']}
- Revenu Annuel : {client_data['income']} €
- Score de Crédit (FICO) : {client_data['credit_score']}
- Niveau de Risque : {risk_data['risk_rating']}
- Ratio Dette/Revenu (DTI) : {risk_data['debt_to_income']} (ex: 0.35 signifie 35% de dettes)
- Nombre de paiements en retard (12 derniers mois) : {risk_data['missed_payments']}

TRANSACTION :
- Montant de l'opération : {tx_data['amount']} €
- Catégorie : {tx_data['category']}

Rédigez un rapport d'analyse financière en français contenant :
1. Une évaluation du risque de défaut (basé sur le FICO, DTI et retards de paiements).
2. Une évaluation de l'impact financier de cette transaction.
3. Votre recommandation : 'Recommandation : Risque Faible', 'Recommandation : Risque Modéré' ou 'Recommandation : Risque Élevé'.
"""
        return llm.invoke([
            SystemMessage(content="Vous êtes un analyste de crédit et de risque financier chevronné."),
            HumanMessage(content=prompt)
        ]).content

    def _run_decision_agent(self, client_data: Dict[str, Any], tx_data: Dict[str, Any], fraud_report: str, risk_report: str, compliance_report: str) -> tuple[str, str]:
        """Orchestrates and makes the final decision."""
        llm = get_llm_model()
        if isinstance(llm, SimulatedChatLLM):
            # Simulated final decision
            decision_content = llm.invoke([SystemMessage(content="DecisionAgent Mode"), HumanMessage(content=f"client_id {client_data['id']}")]).content
            verdict = "APPROVED" if "APPROUVE" in decision_content or "APPROVED" in decision_content else "REJECTED"
            return decision_content, verdict
            
        prompt = f"""
Vous êtes le Comité de Décision (DecisionAgent). Vous devez arbitrer le dossier et prendre la décision finale sur la transaction suivante.

DÉTAILS CLIENT & TRANSACTION :
- Client : {client_data['name']} (ID: {client_data['id']})
- Montant : {tx_data['amount']} € chez {tx_data['merchant']}

RAPPORT ANTI-FRAUDE (FraudAgent) :
{fraud_report}

RAPPORT RISQUE FINANCIER (RiskAgent) :
{risk_report}

RAPPORT CONFORMITÉ RAG (ComplianceAgent) :
{compliance_report}

Rédigez la synthèse finale en français. Votre rapport doit contenir :
1. Un récapitulatif des conclusions des trois agents.
2. Une décision finale motivée.
3. La décision sous forme exacte de mot-clé à la toute fin (choisir parmi : 'DÉCISION : APPROUVE', 'DÉCISION : REJETE' ou 'DÉCISION : INSPECTION').
"""
        try:
            response = llm.invoke([
                SystemMessage(content="Vous êtes le président du comité d'octroi de crédit et anti-fraude d'une grande banque."),
                HumanMessage(content=prompt)
            ]).content
            
            # Extract decision code
            if "APPROUVE" in response:
                verdict = "APPROVED"
            elif "REJETE" in response or "REFUSE" in response:
                verdict = "REJECTED"
            else:
                verdict = "UNDER_REVIEW"
                
            return response, verdict
        except Exception as e:
            logger.error(f"Error in DecisionAgent execution: {e}")
            return f"Erreur de délibération finale LLM : {e}", "UNDER_REVIEW"

multi_agent_system = MultiAgentSystem()
