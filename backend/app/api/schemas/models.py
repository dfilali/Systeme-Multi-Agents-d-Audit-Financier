from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class TransactionCreate(BaseModel):
    amount: float = Field(..., gt=0, description="Montant de la transaction en euros")
    merchant: str = Field(..., min_length=1, description="Nom du commerçant")
    category: str = Field(..., description="Catégorie de la transaction")
    location: Optional[str] = Field(None, description="Ville où s'effectue la transaction")

class DecisionRequest(BaseModel):
    client_id: int = Field(..., description="Identifiant unique du client")
    transaction: TransactionCreate

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Requête SQL en langage naturel")

class RAGSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Recherche sémantique dans les directives")

class TrainingResponse(BaseModel):
    success: bool
    metrics: Dict[str, Any]
