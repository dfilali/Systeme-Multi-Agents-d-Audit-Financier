import re
from typing import Dict, Any, List, Tuple
from sqlalchemy import text
from sqlalchemy.orm import Session
from backend.app.core.database import SessionLocal
from backend.app.services.llm_provider import get_llm_model, SimulatedChatLLM
from backend.app.core.logging import get_logger
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger("sql_agent")

DB_SCHEMA_PROMPT = """
Vous êtes un analyste de base de données SQL expert. Vous devez traduire les questions de l'utilisateur en requêtes SQL SQLite valides et UNIQUEMENT en requêtes SQLite.
Voici le schéma de la base de données :

Table 'clients' (Informations sur les clients) :
- id: INTEGER (Clé primaire)
- name: VARCHAR (Nom du client)
- email: VARCHAR (Email unique)
- age: INTEGER (Âge en années)
- income: FLOAT (Revenu annuel en Euros)
- credit_score: INTEGER (Score de crédit FICO entre 300 et 850)
- created_at: DATETIME

Table 'transactions' (Historique des transactions) :
- id: VARCHAR (Clé primaire, UUID)
- client_id: INTEGER (Clé étrangère vers clients.id)
- amount: FLOAT (Montant de la transaction en Euros)
- merchant: VARCHAR (Nom du commerçant)
- category: VARCHAR (Catégorie : alimentation, restaurants, shopping, sante, transport, divertissement, services)
- timestamp: DATETIME (Date et heure)
- location: VARCHAR (Ville)
- is_fraud: INTEGER (0 pour légitime, 1 pour frauduleuse)
- ml_fraud_probability: FLOAT (Probabilité de fraude prédite par le Machine Learning)

Table 'risk_profiles' (Profils de risque financier) :
- client_id: INTEGER (Clé primaire, Clé étrangère vers clients.id)
- risk_rating: VARCHAR (Niveau de risque : Low, Medium, High)
- debt_to_income: FLOAT (Ratio dette/revenu entre 0.0 et 1.0)
- missed_payments: INTEGER (Nombre de paiements manqués/retards)
- last_assessment: DATETIME

Directives strictes :
1. Retournez UNIQUEMENT la requête SQL à l'intérieur d'un bloc de code markdown. Exemple :
```sql
SELECT COUNT(*) FROM clients;
```
2. Ne faites que des requêtes de type SELECT. Ne modifiez jamais la base de données.
3. N'utilisez pas de fonctions ou de syntaxe non supportées par SQLite.
4. Si la question ne peut pas être répondue par une requête SQL, retournez un message expliquant pourquoi.
"""

class SQLAgent:
    def __init__(self):
        self.logger = logger

    def run_query(self, user_question: str) -> Dict[str, Any]:
        """Translates natural language to SQL, runs it, and explains the results."""
        self.logger.info(f"Processing natural language query: '{user_question}'")
        
        llm = get_llm_model()
        
        # If using simulated LLM, let it handle the flow directly as it has direct DB access
        if isinstance(llm, SimulatedChatLLM):
            self.logger.info("Using simulated LLM query execution flow.")
            result_str = llm.invoke([
                SystemMessage(content="SQL Mode"),
                HumanMessage(content=user_question)
            ]).content
            
            # Extract SQL query from simulated output if possible
            sql_match = re.search(r"```sql\n(.*?)\n```", result_str, re.DOTALL)
            sql_query = sql_match.group(1) if sql_match else "SELECT * FROM clients LIMIT 5;"
            
            return {
                "sql": sql_query,
                "result": result_str,
                "success": True,
                "simulated": True
            }
            
        # Real LLM workflow
        try:
            # 1. Generate SQL
            sql_messages = [
                SystemMessage(content=DB_SCHEMA_PROMPT),
                HumanMessage(content=f"Traduisez en SQL : {user_question}")
            ]
            
            sql_generation = llm.invoke(sql_messages).content
            self.logger.info(f"Raw LLM response for SQL generation:\n{sql_generation}")
            
            # Extract SQL using regex
            sql_match = re.search(r"```sql\n(.*?)\n```", sql_generation, re.DOTALL)
            if not sql_match:
                # Retry search without code block formatting
                sql_query = sql_generation.strip()
            else:
                sql_query = sql_match.group(1).strip()
                
            # Clean SQL
            sql_query = sql_query.replace(";", "")
            
            # Check for non-SELECT queries for security
            if not sql_query.lower().startswith("select"):
                return {
                    "sql": sql_query,
                    "error": "Seules les requêtes SELECT sont autorisées pour des raisons de sécurité.",
                    "success": False
                }
                
            # 2. Execute SQL query
            db_results, columns = self._execute_sql(sql_query)
            
            # 3. Format result and generate explanation
            explanation_prompt = f"""
Vous êtes un assistant IA intelligent et analyste financier. Vous devez expliquer les résultats d'une requête SQL exécutée pour répondre à la question suivante : "{user_question}".

Requête SQL exécutée :
```sql
{sql_query}
```

Données retournées (Colonnes : {columns}) :
{db_results[:100]} (affichage limité aux 100 premières lignes)

Veuillez rédiger une explication claire, concise et professionnelle en français pour l'utilisateur. Donnez des chiffres précis s'ils sont présents dans le résultat.
"""
            explanation_messages = [
                SystemMessage(content="Vous êtes un assistant spécialisé en finance et gestion des risques."),
                HumanMessage(content=explanation_prompt)
            ]
            
            explanation = llm.invoke(explanation_messages).content
            
            return {
                "sql": sql_query,
                "raw_results": db_results,
                "columns": columns,
                "result": explanation,
                "success": True,
                "simulated": False
            }
            
        except Exception as e:
            self.logger.error(f"Error in SQL Agent execution: {e}")
            return {
                "sql": locals().get("sql_query", "Inconnu"),
                "error": str(e),
                "success": False
            }

    def _execute_sql(self, sql_query: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Executes SQL query against SQLite database and returns results and column names."""
        db = SessionLocal()
        try:
            result = db.execute(text(sql_query))
            columns = list(result.keys())
            rows = result.fetchall()
            
            # Convert rows to list of dicts
            db_results = []
            for row in rows:
                db_results.append(dict(zip(columns, row)))
                
            return db_results, columns
        finally:
            db.close()

sql_agent = SQLAgent()
