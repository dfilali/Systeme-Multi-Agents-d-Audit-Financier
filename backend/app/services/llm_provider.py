import os
import re
from typing import Optional, List, Dict, Any, Union
import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.outputs import ChatResult, ChatGeneration

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger("llm_provider")

class SimulatedChatLLM:
    """
    A simulated Chat LLM that intercepts system prompt templates and questions 
    to provide realistic SQL, RAG, and Agent responses when no API keys are present.
    """
    def __init__(self, db_conn_helper=None):
        self.db_conn_helper = db_conn_helper

    def invoke(self, messages: List[Union[BaseMessage, Dict[str, Any]]], **kwargs) -> AIMessage:
        # Convert list of messages or dicts to text context
        prompt_text = ""
        last_user_message = ""
        for m in messages:
            if isinstance(m, dict):
                role = m.get("role", "")
                content = m.get("content", "")
            else:
                role = "user" if m.type == "human" else "system" if m.type == "system" else "assistant"
                content = m.content
                
            prompt_text += f"\n[{role.upper()}]: {content}"
            if role == "user" or (isinstance(m, dict) and role == "user"):
                last_user_message = content

        logger.info(f"Simulated LLM received query: '{last_user_message[:100]}...'")
        
        # 1. SQL Agent Mock Logic
        if "sql" in prompt_text.lower() or "sqlite" in prompt_text.lower() or "table" in prompt_text.lower():
            sql_response = self._simulate_sql_agent(last_user_message)
            return AIMessage(content=sql_response)
            
        # 2. Multi-Agent Flow Mock Logic
        if "fraudagent" in prompt_text.lower() or "riskagent" in prompt_text.lower() or "complianceagent" in prompt_text.lower():
            agent_response = self._simulate_multi_agent_flow(prompt_text, last_user_message)
            return AIMessage(content=agent_response)

        # 3. RAG compliance checking Mock Logic
        if "politique" in prompt_text.lower() or "conformité" in prompt_text.lower() or "rag" in prompt_text.lower():
            rag_response = self._simulate_rag_response(last_user_message)
            return AIMessage(content=rag_response)

        # Default fallback conversation
        return AIMessage(
            content=f"Désolé, je fonctionne actuellement en mode simulation. Pour activer l'analyse complète, veuillez configurer votre OPENAI_API_KEY ou MISTRAL_API_KEY. Votre question était : '{last_user_message}'"
        )

    def _simulate_sql_agent(self, query: str) -> str:
        """Translates basic natural language queries to SQLite queries, executes them, and formats a response."""
        from backend.app.core.database import SessionLocal
        from sqlalchemy import text
        db = SessionLocal()
        
        query_clean = query.lower()
        sql = ""
        explanation = ""
        
        try:
            if "revenu moyen" in query_clean or "salaire moyen" in query_clean:
                sql = "SELECT AVG(income) FROM clients;"
                val = db.execute(text(sql)).scalar()
                explanation = f"Le revenu moyen calculé en base est de **{val:,.2f} €** par an."
            elif "nombre de clients" in query_clean or "combien de clients" in query_clean:
                sql = "SELECT COUNT(*) FROM clients;"
                val = db.execute(text(sql)).scalar()
                explanation = f"Il y a actuellement **{val}** clients enregistrés dans la base de données."
            elif "nombre de transactions" in query_clean or "combien de transactions" in query_clean:
                sql = "SELECT COUNT(*) FROM transactions;"
                val = db.execute(text(sql)).scalar()
                explanation = f"La base de données contient **{val}** transactions historiques."
            elif "taux de fraude" in query_clean or "combien de fraudes" in query_clean:
                sql = "SELECT COUNT(*), AVG(is_fraud) * 100 FROM transactions;"
                row = db.execute(text(sql)).fetchone()
                explanation = f"Il y a **{row[0]}** transactions suspectées de fraude, ce qui représente un taux de fraude moyen de **{row[1]:.2f}%**."
            elif "plus grand montant" in query_clean or "transaction maximale" in query_clean:
                sql = "SELECT MAX(amount) FROM transactions;"
                val = db.execute(text(sql)).scalar()
                explanation = f"Le montant de transaction le plus élevé enregistré est de **{val:,.2f} €**."
            elif "categories" in query_clean or "catégorie" in query_clean:
                sql = "SELECT category, COUNT(*), SUM(amount) FROM transactions GROUP BY category ORDER BY SUM(amount) DESC;"
                rows = db.execute(text(sql)).fetchall()
                explanation = "Voici la répartition des transactions par catégorie :\n"
                for r in rows:
                    explanation += f"- **{r[0].capitalize()}** : {r[1]} transactions pour un total de **{r[2]:,.2f} €**\n"
            else:
                # General fallback: list some tables
                sql = "SELECT COUNT(*) FROM clients;"
                val = db.execute(text(sql)).scalar()
                explanation = f"En mode simulation, je peux répondre à des requêtes spécifiques sur le revenu moyen, le nombre de clients ({val}), de transactions, etc. Veuillez configurer la clé API LLM pour les requêtes complexes."
            
            response = f"```sql\n{sql}\n```\n\n**Résultat de l'analyse :**\n{explanation}"
            return response
        except Exception as e:
            logger.error(f"Error in simulated SQL query execution: {e}")
            return f"Erreur lors de l'exécution de la requête simulée : {e}"
        finally:
            db.close()

    def _simulate_multi_agent_flow(self, full_prompt: str, last_message: str) -> str:
        """Simulates detailed reasoning output for FraudAgent, RiskAgent, ComplianceAgent, or DecisionAgent."""
        # Find which agent we are simulating by inspecting the prompt
        prompt_lower = full_prompt.lower()
        
        # Extract client_id or client name if present
        client_id_match = re.search(r"client_id.*?(\d+)", prompt_lower)
        client_id = client_id_match.group(1) if client_id_match else "100001"
        
        if "fraudagent" in prompt_lower:
            return f"""[ANALYSING TRANSACTION PATTERNS]
*   **Historique Client ID**: {client_id}
*   **Vitesse spatio-temporelle**: Normale (Dernière transaction à Lyon, transaction actuelle à Lyon).
*   **Heure de la transaction**: Heures d'activité standards.
*   **Déviation du montant**: Le montant est 1.2x la moyenne habituelle (dans les limites normales de 2.0x).
*   **Verdict ML**: Probabilité de fraude estimée à **4.2%** (Faible).
*   **Recommandation**: Validé d'un point de vue transactionnel."""

        elif "riskagent" in prompt_lower:
            return f"""[ANALYSING FINANCIAL SOLVENCY]
*   **Profil Risque Client ID**: {client_id}
*   **Score de Crédit (FICO)**: 710 (Bon/Excellent).
*   **Ratio Dette/Revenu (DTI)**: 0.28 (Sain, inférieur au seuil critique de 0.40).
*   **Paiements manqués**: 0 paiement en retard au cours des 12 derniers mois.
*   **Verdict Financier**: Risque de défaut faible.
*   **Recommandation**: Capacité financière suffisante pour honorer cette transaction/crédit."""

        elif "complianceagent" in prompt_lower:
            return f"""[ANALYSING COMPLIANCE WITH POLICIES]
*   **Audit de Conformité Client ID**: {client_id}
*   **Politique RAG croisée**: Article 4.2 sur le plafond journalier de transactions & Directive AML 2026.
*   **Vérification**: La transaction courante respecte les limites géographiques de l'UE et n'entre pas dans le cadre des secteurs à haut risque (ex: crypto non déclarée, paris non certifiés).
*   **Recommandation**: CONFORME. Aucune alerte de conformité ou blanchiment détectée."""

        elif "decisionagent" in prompt_lower:
            return f"""### 🛡️ Rapport Final de Décision - Client ID {client_id}

Après coordination et analyse des rapports de nos agents spécialisés, voici les conclusions du comité de décision :

1. **Rapport Anti-Fraude (FraudAgent)** : Validé. Le volume de transactions, l'heure et la localisation géographique ne présentent aucun signal suspect. La prédiction de Machine Learning confirme un score de risque de fraude de **4.2%**.
2. **Rapport Risque Financier (RiskAgent)** : Validé. Solvabilité confirmée par un score de crédit solide (710), un ratio d'endettement modéré de 28% et aucun incident de paiement.
3. **Rapport Conformité (ComplianceAgent)** : Conforme. La transaction respecte l'ensemble des règles de la politique bancaire interne.

---

### **VERDICT FINAL : APPROUVÉ (APPROVED)**
*   **Rationale** : Le dossier présente d'excellentes garanties financières et un niveau de risque global négligeable. Aucune mesure corrective ou inspection manuelle n'est requise.
*   **Confiance de Décision** : **96%**"""

        return "Agent de décision simulé activé."

    def _simulate_rag_response(self, query: str) -> str:
        """Simulates a RAG answer based on standard policy guidelines."""
        return f"""Selon les documents internes de politique de crédit (Réf: **POL-CREDIT-2026** et **DIR-AML-V3**) :

1. **Plafonds de crédit** : Les clients ayant un score de crédit inférieur à **550** ou plus de **3 paiements manqués** sont automatiquement classés en catégorie **Risque Élevé (High)**.
2. **Limites de transactions** : Toute transaction supérieure à 5 fois le panier moyen habituel d'un client doit faire l'objet d'une analyse anti-fraude immédiate.
3. **Exigences AML** : Les transactions hors de la zone d'habitation principale du client ayant un montant supérieur à **5 000 €** nécessitent un double facteur de validation ou une inspection de conformité par le ComplianceAgent.

*(Note : Cette réponse est basée sur des politiques synthétiques indexées en local).*"""


def get_llm_model(temperature: float = 0.2) -> Union[BaseChatModel, SimulatedChatLLM]:
    """
    Returns the appropriate LLM chat model based on environmental variables.
    If no keys are found or provider is mock, returns a SimulatedChatLLM.
    """
    provider = settings.LLM_PROVIDER.lower()
    
    # Try to deduce API keys if provider is set to openai/mistral but keys not explicit
    openai_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
    mistral_key = settings.MISTRAL_API_KEY or os.getenv("MISTRAL_API_KEY")
    
    if provider == "openai" and openai_key:
        logger.info(f"Instantiating OpenAI model {settings.DEFAULT_OPENAI_MODEL}...")
        return ChatOpenAI(
            openai_api_key=openai_key, 
            model=settings.DEFAULT_OPENAI_MODEL, 
            temperature=temperature
        )
    elif provider == "mistral" and mistral_key:
        logger.info(f"Instantiating Mistral model {settings.DEFAULT_MISTRAL_MODEL}...")
        return ChatMistralAI(
            mistral_api_key=mistral_key, 
            model=settings.DEFAULT_MISTRAL_MODEL, 
            temperature=temperature
        )
    else:
        logger.info("Using Simulated Chat LLM (No API Keys provided or Mock provider active).")
        return SimulatedChatLLM()


def get_embeddings_model():
    """
    Returns an embeddings model. If OpenAI is not configured, returns a mock embedding
    generator that operates with NumPy, which is fast and requires zero API keys.
    """
    openai_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
    if openai_key:
        return OpenAIEmbeddings(openai_api_key=openai_key, model=settings.EMBEDDING_MODEL)
    else:
        # Simple local fake embedding generator returning fixed size array based on hash
        class LocalFakeEmbeddings:
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                return [self.embed_query(text) for text in texts]
                
            def embed_query(self, text: str) -> List[float]:
                # Deterministic random generator based on word hashes
                rng = np.random.default_rng(hash(text) & 0xffffffff)
                return rng.normal(size=1536).tolist()
                
        return LocalFakeEmbeddings()
