from pydantic import BaseModel, EmailStr
from typing import Optional

class UserBase(BaseModel):
    email: EmailStr

class UserCreate(UserBase):
    password: str

class UserOut(UserBase):
    id: str
    full_name: Optional[str] = None
    age_range: Optional[str] = None

    class Config:
        from_attributes = True
# app/schemas/profile.py  (or wherever you keep schemas)
