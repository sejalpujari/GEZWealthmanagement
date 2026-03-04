from fastapi import APIRouter, HTTPException
from app.dependencies import get_current_user
from app.schemas.user import UserCreate, UserOut
from app.database import supabase

router = APIRouter()


def _is_timeout_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "timed out" in message or "connecttimeout" in message or "timeout" in message

@router.post("/signup", response_model=UserOut)
async def signup(user: UserCreate):
    try:
        res = supabase.auth.sign_up({
            "email": user.email,
            "password": user.password,
        })
        if not res or not res.user:
            raise HTTPException(status_code=400, detail="Signup failed. Please verify your email and try again.")
        return {"id": res.user.id, "email": user.email}

    except HTTPException:
        raise
    except Exception as e:
        if _is_timeout_error(e):
            raise HTTPException(
                status_code=504,
                detail="Auth provider timeout. Please check internet/VPN/firewall and retry.",
            )
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/login")
async def login(user: UserCreate):
    try:
        res = supabase.auth.sign_in_with_password({
            "email": user.email,
            "password": user.password,
        })
        if res.session:
            return {"access_token": res.session.access_token}
        raise HTTPException(status_code=401, detail="Invalid credentials")
    except HTTPException:
        raise
    except Exception as e:
        if _is_timeout_error(e):
            raise HTTPException(
                status_code=504,
                detail="Auth provider timeout. Please check internet/VPN/firewall and retry.",
            )
        raise HTTPException(status_code=401, detail=str(e))
