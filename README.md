# 🛡️ AI Decision Intelligence System - Système Multi-Agents d'Audit Financier

[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-1C3C3C.svg?style=flat&logo=chainlink)](https://github.com/langchain-ai/langchain)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg?style=flat&logo=scikit-learn)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg?style=flat&logo=docker)](https://www.docker.com)

Système d'aide à la décision financière combinant un **moteur prédictif de Machine Learning (Random Forest)**, un **agent analytique Text-to-SQL**, un **moteur RAG (Retrieval-Augmented Generation)** de conformité réglementaire, et une **boucle multi-agents autonome** pour l'audit et la validation des transactions financières en temps réel.

L'interface utilisateur (Single Page App) adopte un design **Glassmorphism sombre de style premium**, intégrant un tableau de bord des risques, une console d'audit dynamique, un terminal SQL interactif, un moteur de recherche RAG et un moniteur de performances techniques (latences en millisecondes).

---

## 🏛️ Architecture du Système (End-to-End)

```mermaid
graph TD
    subgraph UI ["Frontend (SPA Premium Glassmorphism)"]
        Dash["Tableau de Bord KPI & Risques"]
        AuditConsole["Bureau d'Audit & Console Multi-Agents"]
        SQLConsole["Terminal SQL en Langage Naturel"]
        RAGSearch["Recherche Directives Conformité"]
        MonitorPanel["Monitoring des Latences (ms)"]
    end

    subgraph API ["Backend API (FastAPI)"]
        Routes["API Routes (/clients, /decisions, /analytics, /policies, /metrics)"]
        Middleware["Process Latency Middleware (Metrics)"]
    end

    subgraph DB ["Couche Données"]
        SQLite[("Base SQLite (clients, transactions, risk_profiles)")]
        DocStore["Directives de conformité (RAG txt)"]
    end

    subgraph Core ["Moteurs IA & ML"]
        ML["Random Forest (Inférence & Entraînement)"]
        RAG["Moteur RAG (Embeddings + Similarité Cosinus)"]
        Text2SQL["SQL Agent (Text-to-SQL SQLite)"]
    end

    subgraph Agents ["Comité Multi-Agents (Boucle d'Audit)"]
        Orchestrator["DecisionAgent (Orchestrateur)"]
        Fraud["FraudAgent (ML + Comportement)"]
        Risk["RiskAgent (Solvabilité FICO/DTI)"]
        Compliance["ComplianceAgent (RAG Conformité)"]
    end

    %% Interactions UI/API
    Dash & AuditConsole & SQLConsole & RAGSearch & MonitorPanel -->|Requêtes REST| Routes
    Routes --> Middleware
    
    %% Interactions API/Moteurs/DB
    Middleware --> Core
    Middleware --> Agents
    
    %% Moteurs & DB
    Text2SQL -->|Exécute SQL Read-Only| SQLite
    RAG -->|Recherche vectorielle| DocStore
    ML -->|Lecture/Écriture Features| SQLite
    
    %% Agents Flow
    Orchestrator -->|1. Analyse transactions| Fraud
    Orchestrator -->|2. Analyse finances| Risk
    Orchestrator -->|3. Audit RAG| Compliance
    Fraud & Risk & Compliance -->|Rapports d'audit| Orchestrator
    Orchestrator -->|Décision Finale & Rationale| AuditConsole
```

---

## 🛡️ Fonctionnement du Comité Multi-Agents

Lorsqu'une transaction candidate ou un dossier client est soumis à l'audit, le **DecisionAgent** orchestre une délibération asynchrone entre 3 agents spécialistes :

1.  **FraudAgent (Analyste Anti-Fraude)** : Évalue les signaux comportementaux de la transaction (montant inhabituel comparé à la moyenne historique, heure tardive suspecte, vitesse de déplacement géographique) et extrait la probabilité de fraude calculée par le modèle Random Forest local.
2.  **RiskAgent (Analyste de Risques)** : Analyse la solvabilité du client en inspectant son score FICO (crédit), son ratio Dette/Revenu (DTI) et son historique d'incidents de paiement sur les 12 derniers mois.
3.  **ComplianceAgent (Officier de Conformité)** : Effectue une recherche sémantique (RAG) dans les documents de politique interne pour vérifier la conformité de la transaction aux limites d'octroi de crédit et aux directives anti-blanchiment (AML).

**DecisionAgent (Orchestrateur)** rassemble ces 3 audits spécialisés, formule un rapport de synthèse complet expliquant le rationale et émet le verdict final :
*   `APPROUVE` (APPROVED) : Le dossier présente des risques minimes.
*   `REJETE` (REJECTED) : Fraude suspectée ou solvabilité insuffisante détectée.
*   `INSPECTION` (UNDER_REVIEW) : Anomalies légères nécessitant une double validation humaine.

---

## ⚙️ Installation & Lancement Rapide

### Option 1 : Déploiement Local

#### 1. Préparation de l'environnement
```bash
git clone https://github.com/dfilali/ai-decision-intelligence-system.git
cd ai-decision-intelligence-system
python3 -m venv .venv
source .venv/bin/activate
```

#### 2. Installation des dépendances
```bash
pip install -r backend/requirements.txt
```

#### 3. Configuration de l'environnement (Optionnel)
Créez un fichier `.env` à la racine si vous souhaitez utiliser des LLM distants :
```env
OPENAI_API_KEY=votre_cle_openai
MISTRAL_API_KEY=votre_cle_mistral
LLM_PROVIDER=openai # Ou "mistral" / "mock" (simulation locale par défaut)
```
*Note : Si aucune clé n'est fournie, le système utilise un LLM de simulation intelligent local (`SimulatedChatLLM`) lui permettant de fonctionner de manière réaliste hors-ligne.*

#### 4. Lancer le serveur
```bash
export PYTHONPATH=.
python3 backend/app/main.py
```
*(ou lancez uvicorn : `uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000`)*

L'interface est accessible sur [http://127.0.0.1:8000](http://127.0.0.1:8000).

---

### Option 2 : Lancement en un clic avec Docker (Recommandé)

Docker Compose orchestre le montage de l'image Python et gère les volumes persistants pour les bases de données SQLite, les métadonnées et les rapports.

```bash
docker compose up --build
```
Accédez au dashboard sur [http://localhost:8000](http://localhost:8000).

---

## 📊 Monitoring des Performances Techniques
Le système intègre un middleware asynchrone qui chronomètre chaque composant clé et expose les statistiques en temps réel sur l'endpoint `/api/v1/metrics` et directement dans l'onglet **Performance** du Dashboard :
*   **Latence d'Inférence ML** : Temps de calcul du Random Forest local (généralement < 5ms).
*   **Latence de Recherche RAG** : Indexation NumPy et calcul des similarités cosinus (généralement < 10ms).
*   **Latence SQL Agent** : Traduction de la question par le LLM et exécution SQLite (dépend du fournisseur LLM).
*   **Orchestration Multi-Agent** : Durée totale du cycle de délibération des 4 agents (ML + RAG + LLM).
