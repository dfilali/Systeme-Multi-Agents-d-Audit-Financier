import random
import uuid
from datetime import datetime, timedelta
from faker import Faker
from sqlalchemy.orm import Session
from backend.app.core.database import Client, Transaction, RiskProfile
from backend.app.core.logging import get_logger

logger = get_logger("data_generator")
fake = Faker("fr_FR")

# Constants
CATEGORIES = {
    "alimentation": ["Carrefour", "Auchan", "Leclerc", "Monoprix", "Lidl"],
    "restaurants": ["McDonalds", "Uber Eats", "Bistrot Parisien", "Pizzeria", "Starbucks"],
    "shopping": ["Amazon", "FNAC", "Zara", "Decathlon", "Vinted"],
    "sante": ["Pharmacie Centrale", "Dentiste", "Opticien", "Laboratoire"],
    "transport": ["SNCF", "RATP", "TotalEnergies", "Uber", "Blablacar"],
    "divertissement": ["Netflix", "Spotify", "Cinéma Pathé", "Fnac Spectacles", "Nintendo"],
    "services": ["EDF", "Orange", "Loyer", "Assurance", "Impôts"]
}

CITIES = ["Paris", "Lyon", "Marseille", "Toulouse", "Nice", "Nantes", "Strasbourg", "Bordeaux", "Lille", "Rennes"]

def generate_risk_rating(credit_score: int, debt_to_income: float, missed_payments: int) -> str:
    """Classifies risk level based on financial attributes."""
    if credit_score < 550 or missed_payments >= 3 or debt_to_income > 0.50:
        return "High"
    elif credit_score > 700 and missed_payments == 0 and debt_to_income < 0.30:
        return "Low"
    else:
        return "Medium"

def generate_mock_data(db: Session, num_clients: int = 1000):
    """Generates clients, their risk profiles, and historical transactions."""
    logger.info(f"Starting data generation for {num_clients} clients...")
    
    # Check if database is already populated
    if db.query(Client).count() > 0:
        logger.info("Database already populated. Skipping generation.")
        return

    # To optimize insertion speed
    clients_to_insert = []
    risk_profiles_to_insert = []
    transactions_to_insert = []
    
    now = datetime.utcnow()
    
    for i in range(num_clients):
        # 1. Create Client
        income = round(random.lognormvariate(10.3, 0.5), -2)  # Log-normal distribution of income
        income = max(12000.0, min(income, 300000.0))  # Bound income
        
        # Credit score: correlates slightly with income
        credit_score_base = int(300 + (income / 300000.0) * 400 + random.randint(0, 150))
        credit_score = max(300, min(credit_score_base, 850))
        
        client = Client(
            id=100000 + i,
            name=fake.name(),
            email=f"client_{100000+i}_{fake.free_email()}",
            age=random.randint(18, 80),
            income=income,
            credit_score=credit_score,
            created_at=now - timedelta(days=random.randint(60, 365))
        )
        clients_to_insert.append(client)
        
        # 2. Create Risk Profile
        debt_to_income = round(random.betavariate(2, 5) * 0.8, 2)  # Beta distribution (most around 0.1 - 0.4)
        missed_payments = 0
        if credit_score < 600:
            missed_payments = random.choices([0, 1, 2, 3, 4, 5], weights=[20, 30, 25, 15, 7, 3])[0]
        elif credit_score < 700:
            missed_payments = random.choices([0, 1, 2], weights=[70, 20, 10])[0]
            
        risk_rating = generate_risk_rating(credit_score, debt_to_income, missed_payments)
        
        risk_profile = RiskProfile(
            client_id=client.id,
            risk_rating=risk_rating,
            debt_to_income=debt_to_income,
            missed_payments=missed_payments,
            last_assessment=now
        )
        risk_profiles_to_insert.append(risk_profile)
        
        # 3. Create Transactions
        num_tx = random.randint(15, 30)
        avg_tx_amount = max(10.0, income / 1000.0)  # Average transaction amount matches income
        
        client_city = random.choice(CITIES)
        
        for _ in range(num_tx):
            category = random.choice(list(CATEGORIES.keys()))
            merchant = random.choice(CATEGORIES[category])
            
            # Base amount logic
            if category == "services":
                amount = round(random.uniform(30.0, 250.0), 2)
            elif category == "alimentation":
                amount = round(random.uniform(10.0, 150.0), 2)
            elif category == "restaurants":
                amount = round(random.uniform(5.0, 80.0), 2)
            elif category == "divertissement":
                amount = round(random.uniform(10.0, 60.0), 2)
            else:
                amount = round(random.expovariate(1.0 / avg_tx_amount), 2)
                amount = max(1.0, amount)
                
            tx_time = now - timedelta(
                days=random.randint(0, 45),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            
            # Fraud indicators (default 0)
            is_fraud = 0
            location = client_city
            
            # Inject fraud patterns (about 1.5% probability)
            if random.random() < 0.015:
                is_fraud = 1
                fraud_type = random.choice(["velocity", "amount", "location", "night"])
                
                if fraud_type == "amount":
                    # Giant amount compared to average
                    amount = round(avg_tx_amount * random.uniform(8.0, 20.0), 2)
                    category = "shopping"
                    merchant = "Amazon"
                elif fraud_type == "location":
                    # Location far from home
                    location = random.choice([c for c in CITIES if c != client_city])
                    amount = round(random.uniform(100.0, 800.0), 2)
                elif fraud_type == "night":
                    # Middle of the night high amount
                    tx_time = tx_time.replace(hour=random.choice([2, 3, 4]))
                    amount = round(random.uniform(200.0, 1200.0), 2)
                    category = "divertissement"
                    merchant = "Casinos"
                elif fraud_type == "velocity":
                    # Fast consecutive tx in another city (handled by timing and location)
                    location = "London"
                    amount = round(random.uniform(50.0, 300.0), 2)
            
            tx = Transaction(
                id=str(uuid.uuid4()),
                client_id=client.id,
                amount=amount,
                merchant=merchant,
                category=category,
                timestamp=tx_time,
                location=location,
                is_fraud=is_fraud
            )
            transactions_to_insert.append(tx)

    # Bulk insert
    logger.info("Saving generated clients to database...")
    db.add_all(clients_to_insert)
    db.commit()
    
    logger.info("Saving risk profiles to database...")
    db.add_all(risk_profiles_to_insert)
    db.commit()
    
    logger.info("Saving transactions to database...")
    db.add_all(transactions_to_insert)
    db.commit()
    
    logger.info(f"Database generation complete. Inserted {len(clients_to_insert)} clients, {len(risk_profiles_to_insert)} risk profiles, and {len(transactions_to_insert)} transactions.")
