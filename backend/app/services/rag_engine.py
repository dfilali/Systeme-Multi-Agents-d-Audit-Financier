import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.services.llm_provider import get_llm_model, get_embeddings_model, SimulatedChatLLM
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger("rag_engine")

POLITIQUES_CREDIT = """
POL-CREDIT-2026 : DIRECTIVES GÉNÉRALES D'OCTROI DE CRÉDIT ET DE GESTION DES RISQUES

1. CLASSIFICATION DES PROFILS DE RISQUE :
- Un client est classifié comme "Risque Élevé" (High Risk) si son score de crédit FICO est inférieur à 550, ou si son ratio Dette/Revenu (DTI) dépasse 50% (0.50), ou s'il a accumulé 3 paiements manqués ou plus dans les 12 derniers mois.
- Un client est classifié comme "Risque Faible" (Low Risk) si son score de crédit est supérieur à 700, son ratio Dette/Revenu (DTI) est inférieur à 30% (0.30) et s'il n'a aucun paiement manqué.
- Tous les autres clients sont classifiés comme "Risque Modéré" (Medium Risk).

2. RÈGLES DE VALIDATION AUTOMATIQUE DES TRANSACTIONS :
- Règle 2.1 : Toute transaction d'un montant supérieur à 10 000 € nécessite une vérification d'identité renforcée (KYC) et une validation manuelle.
- Règle 2.2 : Les transactions dont le montant est 5 fois supérieur au montant moyen historique des transactions du client doivent être bloquées temporairement pour vérification de fraude.
- Règle 2.3 : Les transactions effectuées en dehors du pays ou de la région de résidence principale du client (transactions "out-of-city") pour un montant de plus de 1 000 € nécessitent une alerte immédiate si le client a un profil de risque "High Risk".

3. RATIO DETTE SUR REVENU (DTI) MAXIMUMS :
- Le ratio Dette/Revenu (DTI) maximum toléré pour l'octroi d'une nouvelle facilité de paiement est de 45% (0.45) pour les clients de la catégorie "Risque Modéré".
- Aucun crédit ou facilité de paiement ne peut être accordé à un client de la catégorie "Risque Élevé", sauf dérogation exceptionnelle approuvée par le Directeur des Risques.
"""

REGLES_CONFORMITE = """
DIR-AML-V3 : DIRECTIVES DE CONFORMITÉ POUR LA LUTTE CONTRE LE BLANCHIMENT (AML) ET LE FINANCEMENT DU TERRORISME

1. ACTIVITÉS SUSPECTES ET VÉLOCITÉ :
- Règle AML-1.1 : Des transactions multiples (plus de 3) effectuées en moins de 10 minutes par le même client dans des zones géographiques différentes (vélocité impossible) doivent être automatiquement bloquées.
- Règle AML-1.2 : Le transfert de fonds vers des juridictions à haut risque ou non coopératives doit déclencher une vérification manuelle par le ComplianceAgent.
- Règle AML-1.3 : Les transactions effectuées entre 23h00 et 5h00 du matin pour un montant cumulé supérieur à 2 000 € sur une période de 24h doivent être auditées pour risque de vol de carte.

2. CONFORMITÉ DES COMPORTEMENTS TRANSACTIONNELS :
- Règle AML-2.1 : Tout client ayant plus de 2 alertes actives de fraude au cours du dernier mois doit être placé sous surveillance renforcée avec blocage temporaire de son compte.
- Règle AML-2.2 : Les transactions liées aux jeux en ligne, aux casinos ou aux cryptomonnaies d'un montant supérieur à 500 € pour des clients à faible revenu (moins de 20 000 € annuels) sont interdites par la politique interne de protection des consommateurs.
"""

class RAGEngine:
    def __init__(self):
        self.documents: List[Dict[str, str]] = []
        self.embeddings_model = get_embeddings_model()
        self.embeddings: List[np.ndarray] = []
        
        # Bootstrap default documents if empty
        self._ensure_documents_exist()
        self.index_documents()

    def _ensure_documents_exist(self):
        """Creates sample compliance txt files if they don't exist yet."""
        try:
            settings.RAG_DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
            credit_path = settings.RAG_DOCUMENT_DIR / "politique_credit.txt"
            aml_path = settings.RAG_DOCUMENT_DIR / "regles_conformite.txt"
            
            if not credit_path.exists():
                with open(credit_path, "w", encoding="utf-8") as f:
                    f.write(POLITIQUES_CREDIT)
            if not aml_path.exists():
                with open(aml_path, "w", encoding="utf-8") as f:
                    f.write(REGLES_CONFORMITE)
        except Exception as e:
            logger.error(f"Error creating policy documents: {e}")

    def index_documents(self):
        """Loads files, chunks them by paragraphs, and generates embeddings."""
        logger.info("Indexing policy documents...")
        self.documents = []
        self.embeddings = []
        
        try:
            files = list(settings.RAG_DOCUMENT_DIR.glob("*.txt"))
            for filepath in files:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Split by sections or double newlines (paragraphs)
                chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
                
                for idx, chunk in enumerate(chunks):
                    doc_id = f"{filepath.name}_chunk_{idx}"
                    self.documents.append({
                        "id": doc_id,
                        "filename": filepath.name,
                        "text": chunk
                    })
            
            if self.documents:
                texts = [d["text"] for d in self.documents]
                # Embed docs
                vectors = self.embeddings_model.embed_documents(texts)
                self.embeddings = [np.array(v) for v in vectors]
                logger.info(f"Indexed {len(self.documents)} paragraphs from {len(files)} files.")
            else:
                logger.warning("No documents found to index.")
        except Exception as e:
            logger.error(f"Error indexing documents: {e}")

    def search(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Performs cosine similarity search over indexed chunks."""
        if not self.documents or not self.embeddings:
            return []
            
        try:
            # Embed query
            query_vector = np.array(self.embeddings_model.embed_query(query))
            
            # Compute cosine similarities
            scores = []
            for doc_vector in self.embeddings:
                dot_product = np.dot(query_vector, doc_vector)
                norm_q = np.linalg.norm(query_vector)
                norm_d = np.linalg.norm(doc_vector)
                
                if norm_q > 0 and norm_d > 0:
                    similarity = dot_product / (norm_q * norm_d)
                else:
                    similarity = 0.0
                scores.append(similarity)
                
            # Rank indices
            ranked_indices = np.argsort(scores)[::-1][:top_k]
            
            results = []
            for idx in ranked_indices:
                results.append({
                    "document": self.documents[idx],
                    "score": float(scores[idx])
                })
            return results
            
        except Exception as e:
            logger.error(f"Error during RAG search: {e}")
            # Fallback search based on simple keyword match
            results = []
            query_words = set(query.lower().split())
            for doc in self.documents:
                doc_text = doc["text"].lower()
                matches = sum(1 for word in query_words if word in doc_text)
                if matches > 0:
                    results.append({
                        "document": doc,
                        "score": matches / len(query_words)
                    })
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]

    def verify_compliance(self, client_data: Dict[str, Any], risk_data: Dict[str, Any], tx_data: Dict[str, Any]) -> Dict[str, Any]:
        """Uses RAG contexts to determine whether a transaction/client behaves conformantly."""
        # Formulate compliance query
        query = f"règles de validation transaction montant {tx_data.get('amount')} catégorie {tx_data.get('category')} risque {risk_data.get('risk_rating')}"
        
        # Search documents
        retrieved_contexts = self.search(query, top_k=3)
        context_str = "\n---\n".join([r["document"]["text"] for r in retrieved_contexts])
        
        llm = get_llm_model()
        if isinstance(llm, SimulatedChatLLM):
            # For the simulator, we call its RAG compliance mock logic
            compliance_report = llm.invoke([
                SystemMessage(content="Compliance RAG Mode"),
                HumanMessage(content=f"Client ID: {client_data.get('id')}")
            ]).content
            return {
                "is_compliant": "CONFORME" in compliance_report or "APPROVED" in compliance_report,
                "report": compliance_report,
                "retrieved_policies": [r["document"]["text"] for r in retrieved_contexts]
            }

        # Real LLM Compliance Evaluation
        prompt = f"""
Vous êtes un Agent de Conformité Bancaire (ComplianceAgent). Vous devez évaluer si la transaction suivante est conforme aux politiques internes de la banque.

CONTEXTE CLIENT :
- Client ID : {client_data.get('id')}
- Nom : {client_data.get('name')}
- Revenu Annuel : {client_data.get('income')} €
- Score de Crédit : {client_data.get('credit_score')}
- Niveau de Risque Financier : {risk_data.get('risk_rating')}
- Ratio Dette/Revenu (DTI) : {risk_data.get('debt_to_income')}
- Paiements Manqués : {risk_data.get('missed_payments')}

DÉTAILS DE LA TRANSACTION À AUDITER :
- Montant : {tx_data.get('amount')} €
- Catégorie : {tx_data.get('category')}
- Commerçant : {tx_data.get('merchant')}
- Localisation : {tx_data.get('location')}
- Heure/Date : {tx_data.get('timestamp')}

DIRECTIVES ET POLITIQUES INTERNES ISSUES DU RAG :
{context_str}

Veuillez auditer ce dossier. 
Votre réponse doit se terminer par une décision claire : 'DÉCISION : CONFORME' ou 'DÉCISION : NON_CONFORME' (avec justification).
"""
        try:
            response = llm.invoke([
                SystemMessage(content="Vous êtes un auditeur de conformité réglementaire AML et crédit."),
                HumanMessage(content=prompt)
            ]).content
            
            is_compliant = "DÉCISION : CONFORME" in response or "DÉCISION: CONFORME" in response
            
            return {
                "is_compliant": is_compliant,
                "report": response,
                "retrieved_policies": [r["document"]["text"] for r in retrieved_contexts]
            }
        except Exception as e:
            logger.error(f"Error evaluating compliance via LLM: {e}")
            return {
                "is_compliant": True,
                "report": f"Erreur d'audit LLM : {e}. Validation automatique par défaut.",
                "retrieved_policies": []
            }

rag_engine = RAGEngine()
