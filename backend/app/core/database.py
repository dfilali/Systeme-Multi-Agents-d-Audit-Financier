from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from backend.app.core.config import settings

# Database engine and sessionmaker
engine = create_engine(
    settings.DATABASE_URL, 
    connect_args={"check_same_thread": False}  # Needed for SQLite
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Client(Base):
    __tablename__ = "clients"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True)
    age = Column(Integer, nullable=False)
    income = Column(Float, nullable=False)
    credit_score = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    transactions = relationship("Transaction", back_populates="client", cascade="all, delete-orphan")
    risk_profile = relationship("RiskProfile", uselist=False, back_populates="client", cascade="all, delete-orphan")


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(String, primary_key=True, index=True)
    client_id = Column(Integer, ForeignKey("clients.id", ondelete="CASCADE"), nullable=False)
    amount = Column(Float, nullable=False)
    merchant = Column(String, nullable=False)
    category = Column(String, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    location = Column(String, nullable=False)
    is_fraud = Column(Integer, default=0)  # 0: Legitimate, 1: Fraudulent
    ml_fraud_probability = Column(Float, nullable=True)  # Store cached predictions

    # Relationships
    client = relationship("Client", back_populates="transactions")


class RiskProfile(Base):
    __tablename__ = "risk_profiles"

    client_id = Column(Integer, ForeignKey("clients.id", ondelete="CASCADE"), primary_key=True)
    risk_rating = Column(String, nullable=False)  # "Low", "Medium", "High"
    debt_to_income = Column(Float, nullable=False)
    missed_payments = Column(Integer, default=0)
    last_assessment = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    client = relationship("Client", back_populates="risk_profile")


def get_db():
    """Dependency helper to yield database session and close it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Creates all tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
