from models import Portfolio
from sqlalchemy.orm import Session
import uuid

def create_portfolio(db: Session, user_id: str, name: str, allocation: list):
    new_portfolio = Portfolio(
        id=str(uuid.uuid4()),
        user_id=user_id,
        name=name,
        allocation=allocation
    )
    db.add(new_portfolio)
    db.commit()
    db.refresh(new_portfolio)
    return new_portfolio

def get_portfolios(db: Session, user_id: str):
    return db.query(Portfolio).filter(Portfolio.user_id == user_id).all()