import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    APP_NAME: str = "AI Decision Intelligence System"
    API_V1_STR: str = "/api/v1"
    
    # Base Directories
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = BASE_DIR.parent / "data"
    
    # Database
    DATABASE_URL: str = f"sqlite:///{DATA_DIR}/decision_system.db"
    
    # LLM Settings
    OPENAI_API_KEY: Optional[str] = None
    MISTRAL_API_KEY: Optional[str] = None
    LLM_PROVIDER: str = "openai"  # "openai", "mistral", "mock"
    
    DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
    DEFAULT_MISTRAL_MODEL: str = "mistral-large-latest"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # Paths for Agent Data
    RAG_DOCUMENT_DIR: Path = DATA_DIR / "documents"
    VECTOR_DB_DIR: Path = DATA_DIR / "vectorstore"
    
    # ML Model Path
    ML_MODEL_PATH: Path = DATA_DIR / "models" / "fraud_model.joblib"
    ML_SCALER_PATH: Path = DATA_DIR / "models" / "scaler.joblib"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Ensure required directories exist
settings = Settings()
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.RAG_DOCUMENT_DIR, exist_ok=True)
os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
os.makedirs(settings.DATA_DIR / "models", exist_ok=True)
