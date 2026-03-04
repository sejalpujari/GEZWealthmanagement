from pydantic import BaseModel
from typing import List


from pydantic import BaseModel, EmailStr
from typing import Optional
# ────────────────────────────────────────────────
# Partial update model – only fields you want to allow updating
# ────────────────────────────────────────────────
class ProfileUpdate(BaseModel):
    age_range: Optional[str] = None
    country: Optional[str] = None
    monthly_investment: Optional[str] = None
    primary_goal: Optional[str] = None
    time_horizon: Optional[str] = None
    market_reaction: Optional[str] = None
    risk_style: Optional[str] = None
    experience: Optional[str] = None
    existing_investments: Optional[str] = None
    preferences: Optional[str] = None

    class Config:
        extra = "forbid"  # reject unknown fields

class ProfileAnswers(BaseModel):
    answers: List[str]

class ProfileOut(BaseModel):
    id: str
    profile_code: str
    email: EmailStr
    age_range: Optional[str] = None
    country: Optional[str] = None
    monthly_investment: Optional[str] = None
    primary_goal: Optional[str] = None
    time_horizon: Optional[str] = None
    market_reaction: Optional[str] = None
    risk_style: Optional[str] = None
    experience: Optional[str] = None
    existing_investments: Optional[str] = None
    preferences: Optional[str] = None
    updated_at: Optional[str] = None

    class Config:
        from_attributes = True
