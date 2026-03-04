# app/dependencies.py

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from app.database import supabase  # your supabase client

security = HTTPBearer()

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> dict:
    """
    Verifies JWT and returns user info
    """

    try:
        token = credentials.credentials   # <-- actual JWT

        user_response = supabase.auth.get_user(token)

        if not user_response.user:
            raise Exception("No user found in token")

        user = user_response.user

        return {
            "id": user.id,
            "email": user.email,
            "role": user.role,
            "confirmed": user.confirmed_at is not None,
        }

    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
