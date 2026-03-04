from typing import Any, Dict, List
from fastapi import APIRouter, Depends, HTTPException
from app.dependencies import get_current_user
from app.database import supabase
from app.schemas.portfolio import ProfileOut 
from app.schemas.portfolio import ProfileUpdate
import numpy as np
from app import ml_model
from app.mcp_portfolio_tools import ChatToolRequest, route_chat_and_apply_core

router = APIRouter()
from pydantic import BaseModel

class ProfileAnswers(BaseModel):
    answers: List[str]


class ChatAsset(BaseModel):
    name: str
    value: float
    color: str | None = None
    description: str | None = None


class ChatRouteRequest(BaseModel):
    message: str
    current_portfolio: List[ChatAsset]


def _portfolio_dict(assets: List[ChatAsset]) -> Dict[str, float]:
    return {asset.name: float(asset.value) for asset in assets}


def _portfolio_list(weights: Dict[str, float], original_assets: List[ChatAsset]) -> List[Dict[str, Any]]:
    color_index = {asset.name: asset.color for asset in original_assets if asset.color}
    desc_index = {asset.name: asset.description for asset in original_assets if asset.description}
    return [
        {
            "name": name,
            "value": float(value),
            "color": color_index.get(name, "#6b7280"),
            "description": desc_index.get(name, f"Allocation for {name.lower()}"),
        }
        for name, value in weights.items()
    ]


@router.patch("/profile", response_model=Dict[str, Any])
async def update_profile(
    update_data: ProfileUpdate,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    user_id = current_user["id"]

    # Convert to dict, remove None values (partial update)
    update_dict = update_data.dict(exclude_unset=True)
    if not update_dict:
        raise HTTPException(status_code=400, detail="No fields provided to update")

    # Optional: add updated_at
    update_dict["updated_at"] = "now()"

    try:
        # Upsert (update if exists, insert if not – but should always exist)
        response = supabase.table("profiles").update(update_dict).eq("id", user_id).execute()

        if not response.data:
            # If no row was updated → maybe profile doesn't exist yet
            raise HTTPException(status_code=404, detail="Profile not found for this user")

        updated_profile = response.data[0]

        # Re-fetch full profile + run prediction (same logic as GET)
        full_profile = supabase.table("profiles").select("*").eq("id", user_id).single().execute().data

        if not full_profile:
            raise HTTPException(status_code=500, detail="Failed to reload updated profile")

        # ────────────────────────────────────────────────
        # Run prediction (copy-paste or refactor into shared function)
        # Adjust field names to match your ML model's expected order!
        # ────────────────────────────────────────────────
        features_list = [
            full_profile.get("age_range"),
            full_profile.get("country"),
            full_profile.get("monthly_investment"),
            full_profile.get("primary_goal"),
            full_profile.get("time_horizon"),
            full_profile.get("market_reaction"),
            full_profile.get("risk_style"),
            full_profile.get("experience"),
            full_profile.get("existing_investments"),
            full_profile.get("preferences"),
        ]

        # Convert None → some default value your model expects
        features_list = [v if v is not None else "" for v in features_list]

        features = np.array([features_list])

        if ml_model.model is None:
            raise HTTPException(500, "ML model not loaded")

        pred = ml_model.model.predict(features)[0]
        pred = np.maximum(pred, 0)
        total = np.sum(pred)
        if total > 0:
            pred = (pred / total) * 100
        pred = np.round(pred, 1)

        initial_portfolio = [
            {
                "name": name,
                "value": float(value),
                "color": color,
                "description": f"Predicted allocation for {name.lower()}"
            }
            for name, value, color in zip(ml_model.ASSET_NAMES, pred, ml_model.ASSET_COLORS)
            if value > 0.5
        ]

        return {
            "profile": full_profile,
            "initial_portfolio": initial_portfolio
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Update failed: {str(e)}")


@router.post("/chat/route", response_model=Dict[str, Any])
async def route_chat_message(
    payload: ChatRouteRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    user_id = current_user["id"]
    profile_row = supabase.table("profiles").select("*").eq("id", user_id).single().execute()
    profile = profile_row.data

    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    current_allocation = _portfolio_dict(payload.current_portfolio)
    routed = route_chat_and_apply_core(
        ChatToolRequest(
            message=payload.message,
            current_allocation=current_allocation,
            profile=profile,
        )
    )

    response: Dict[str, Any] = {
        "mode": routed.get("mode"),
        "reason": routed.get("reason"),
        "message": (
            routed.get("assistant_reply")
            or routed.get("conversational_reply")
            or "Processed chat command."
        ),
        "changed": False,
    }

    adjust_result = routed.get("adjust_allocation")
    repredict_result = routed.get("update_profile_and_repredict")

    if adjust_result and adjust_result.get("allocation"):
        response["allocation_portfolio"] = _portfolio_list(
            adjust_result["allocation"],
            payload.current_portfolio,
        )
        response["changed"] = True
        tool_msg = adjust_result.get("message", "")
        if tool_msg and tool_msg not in response["message"]:
            response["message"] = f'{response["message"]}\n{tool_msg}'

    if repredict_result:
        updates = repredict_result.get("profile_updates_applied", {})
        if updates:
            supabase.table("profiles").update(
                {**updates, "updated_at": "now()"}
            ).eq("id", user_id).execute()
        predicted = repredict_result.get("initial_portfolio", [])
        response["predicted_portfolio"] = predicted
        response["profile_updates_applied"] = updates
        response["changed"] = True
        tool_msg = repredict_result.get("message", "")
        if tool_msg and tool_msg not in response["message"]:
            response["message"] = f'{response["message"]}\n{tool_msg}'

    return response
@router.post("/profile/complete")
async def complete_profile(
    data: ProfileAnswers,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    if len(data.answers) != 10:
        raise HTTPException(400, detail="Expected exactly 10 answers")

    # Reuse the constant from ml_model if possible
    field_names = [
        "age_range", "country", "monthly_investment", "primary_goal",
        "time_horizon", "market_reaction", "risk_style", "experience",
        "existing_investments", "preferences"
    ]

    # Build profile_code (your original logic – fill in the missing part)
    existing = supabase.table("profiles") \
        .select("profile_code") \
        .eq("id", current_user["id"]) \
        .execute()

    if existing.data:
        profile_code = existing.data[0]["profile_code"]
    else:
        count_res = supabase.table("profiles").select("count", count="exact").execute()
        next_num = (count_res.count or 0) + 1
        profile_code = f"profile_{next_num:03d}"

    # Prepare payload
    payload = {
        "id": current_user["id"],
        "profile_code": profile_code,
        "email": current_user.get("email"),
        "updated_at": "now()"
    }

    # Map answers to fields
    for field, value in zip(field_names, data.answers):
        if value is not None and value.strip():  # skip empty
            payload[field] = value

    # ────────────────────────────────────────────────
    # Actually save to Supabase (this line was missing!)
    # ────────────────────────────────────────────────
    response = supabase.table("profiles").upsert(
        payload,
        on_conflict="id"
    ).execute()

    if not response.data:
        raise HTTPException(status_code=500, detail="Failed to save profile")

    saved = response.data[0]

    # Return the saved profile
    return ProfileOut(**saved)
@router.get("/profile", response_model=Dict[str, Any])
async def get_profile(current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        user_id = current_user["id"]

        result = supabase.table("profiles").select("*").eq("id", user_id).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Profile not found")

        profile = result.data[0]

        # ────────────────────────────────────────────────
        # Extract ALL features in the EXACT same order as training
        # Adjust field names to match your actual DB column names
        # ────────────────────────────────────────────────
        features_list = [
            profile.get("age_range"),                    # or "age_group"
            profile.get("country"),                      # or "location"
            profile.get("income_bracket"),               # or "income"
            profile.get("goal"),
            profile.get("time_horizon"),
            profile.get("behavior_downturn"),            # or "risk_style" or whatever you called it
            profile.get("risk_tolerance"),               # or "risk_style"
            profile.get("knowledge_level"),
            profile.get("investment_preferences"),       # or "preferences" or "vehicles"
            profile.get("extra_field", None),            # 10th field – use default if missing
        ]

        # Convert to numpy array (shape: (1, n_features))
        features = np.array([features_list])

        if ml_model.model is None:
            raise HTTPException(status_code=500, detail="ML model not loaded")

        # If your preprocessor is a ColumnTransformer inside the pipeline:
        pred = ml_model.model.predict(features)[0]

        # Rest of your code (normalization, rounding, filtering >0.5, etc.)
        pred = np.maximum(pred, 0)
        total = np.sum(pred)
        if total > 0:
            pred = (pred / total) * 100
        pred = np.round(pred, 1)

        initial_portfolio = [
            {
                "name": name,
                "value": float(value),
                "color": color,
                "description": f"Predicted allocation for {name.lower()}"
            }
            for name, value, color in zip(ml_model.ASSET_NAMES, pred, ml_model.ASSET_COLORS)
            if value > 0.5
        ]

        return {
            "profile": profile,
            "initial_portfolio": initial_portfolio
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
