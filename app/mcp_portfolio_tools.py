from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastmcp import FastMCP
from groq import Groq
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from app import ml_model

# ────────────────────────────────────────────────
# Logging setup
# ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("genz-portfolio-tools")

mcp = FastMCP("genz-portfolio-tools")

FEATURE_COLUMNS = [
    "age_range", "country", "monthly_investment", "primary_goal",
    "time_horizon", "market_reaction", "risk_style", "experience",
    "existing_investments", "preferences",
]

SAFE_RISK_MAP = {
    "very aggressive": "Aggressive",
    "aggressive": "Moderate (balanced)",
    "moderate": "Conservative",
    "conservative": "Very conservative (safety first)",
}

SAFE_PREF_MAP = {
    "Highest possible growth potential": "Capital preservation & low volatility",
    "Tax efficiency & optimization": "Capital preservation & low volatility",
}

# ────────────────────────────────────────────────
# Pydantic models
# ────────────────────────────────────────────────

class AllocationRequest(BaseModel):
    current_allocation: Dict[str, float]
    deltas: Dict[str, float] = Field(default_factory=dict)
    set_targets: Dict[str, float] = Field(default_factory=dict)


class ProfileRepredictRequest(BaseModel):
    profile: Dict[str, Any]
    profile_updates: Dict[str, Any] = Field(default_factory=dict)
    force_safer: bool = False


class ChatToolAction(BaseModel):
    mode: Literal["no_tool", "adjust_allocation", "update_profile_and_repredict", "both"]
    reason: str
    assistant_reply: Optional[str] = None
    deltas: Dict[str, float] = Field(default_factory=dict)
    set_targets: Dict[str, float] = Field(default_factory=dict)
    profile_updates: Dict[str, Any] = Field(default_factory=dict)
    conversational_reply: Optional[str] = None


class ChatToolRequest(BaseModel):
    message: str
    current_allocation: Dict[str, float]
    profile: Dict[str, Any]

# ────────────────────────────────────────────────
# JSON schema expectation for Groq response
# ────────────────────────────────────────────────

TOOL_ACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["no_tool", "adjust_allocation", "update_profile_and_repredict", "both"]
        },
        "reason": {"type": "string"},
        "assistant_reply": {"type": ["string", "null"]},
        "deltas": {"type": "object", "additionalProperties": {"type": "number"}},
        "set_targets": {"type": "object", "additionalProperties": {"type": "number"}},
        "profile_updates": {"type": "object", "additionalProperties": {"type": "string"}},
        "conversational_reply": {"type": ["string", "null"]}
    },
    "required": ["mode", "reason"],
    "additionalProperties": False
}

JSON_ONLY_INSTRUCTION = f"""Respond **ONLY** with valid JSON that matches this schema — nothing else, no markdown, no explanations, no code blocks:

{json.dumps(TOOL_ACTION_JSON_SCHEMA, indent=2)}

Valid examples:

{{
  "mode": "no_tool",
  "reason": "User is greeting or asking explanatory question",
  "assistant_reply": "Hey! How can I help with your portfolio today? 😊"
}}

{{
  "mode": "adjust_allocation",
  "reason": "User requested specific percentage change",
  "assistant_reply": "Got it — reducing Stocks/ETFs by 5%",
  "deltas": {{"Stocks/ETFs": -5.0}}
}}
"""

SYSTEM_PROMPT_TEMPLATE = """
You are VibeWealth — a Gen-Z friendly investment advisor.

Current portfolio allocation:
{allocation_json}

STRICT RULES:
1. If user wants to change allocation (increase/decrease/set %/adjust), use adjust_allocation or both
2. If user wants to become safer/more conservative/less risky/aggressive, use update_profile_and_repredict or both
3. Questions, explanations, greetings → mode = "no_tool"
4. Be concise, friendly, use emojis when natural
5. Respond ONLY with JSON — nothing else.
"""

# ────────────────────────────────────────────────
# Asset name resolution
# ────────────────────────────────────────────────

def _canonical_asset_map(assets: Dict[str, float]) -> Dict[str, str]:
    return {k.lower().strip(): k for k in assets.keys()}


def _resolve_asset_name(name: str, assets: Dict[str, float]) -> Optional[str]:
    query = name.lower().strip()
    index = _canonical_asset_map(assets)

    aliases = {
        "stocks": ["stocks", "stock", "equity", "equities", "stocks/etfs"],
        "bonds": ["bond", "bonds", "fixed income"],
        "crypto": ["crypto", "cryptocurrency", "bitcoin", "ethereum"],
        "cash": ["cash", "savings", "cash/savings"],
        "gold": ["gold"],
        "real estate": ["real estate", "reit", "reits"],
        "esg": ["esg", "sustainable", "ethical"],
    }

    if query in index:
        return index[query]

    for canonical, keys in aliases.items():
        if any(k in query for k in keys):
            for asset in assets:
                if canonical in asset.lower():
                    return asset

    for original in assets:
        if query in original.lower() or original.lower() in query:
            return original

    return None

# ────────────────────────────────────────────────
# JSON parsing with robustness
# ────────────────────────────────────────────────

def _extract_json(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("Empty response from model")

    logger.debug("Raw Groq output (first 1500 chars):\n%s", text[:1500] + ("..." if len(text) > 1500 else ""))

    # Prefer fenced code block
    match = re.search(r'```(?:json)?\s*(.+?)\s*```', text, re.DOTALL | re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end <= start:
            raise ValueError("No JSON-like structure found")
        candidate = text[start:end]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        # Attempt to fix common single-quote issues
        try:
            fixed = re.sub(r"(\w+)'([^']+)'", r'\1"\2"', candidate)
            fixed = re.sub(r"'(\w+)':", r'"\1":', fixed)
            fixed = re.sub(r":\s*'([^']+)'", r': "\1"', fixed)
            return json.loads(fixed)
        except json.JSONDecodeError as fix_e:
            logger.error("JSON parsing failed even after fix attempt.\nCandidate:\n%s", candidate[:800])
            raise ValueError(f"JSON parse failed: {fix_e}")

# ────────────────────────────────────────────────
# Allocation helpers
# ────────────────────────────────────────────────

def _normalize_100(allocation: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(v, 0.0) for v in allocation.values())
    if total <= 0:
        return allocation
    normalized = {k: round(max(v, 0.0) * 100.0 / total, 1) for k, v in allocation.items()}
    drift = round(100.0 - sum(normalized.values()), 1)
    if abs(drift) >= 0.1:
        largest = max(normalized, key=normalized.get)
        normalized[largest] = round(normalized[largest] + drift, 1)
    return normalized


def _apply_set_target(allocation: Dict[str, float], asset: str, target: float) -> Dict[str, float]:
    target = max(0.0, min(100.0, target))
    current = allocation.get(asset, 0.0)
    if abs(current - target) < 1e-9:
        return allocation

    others = [k for k in allocation if k != asset]
    others_sum = sum(max(allocation[k], 0.0) for k in others)
    out = allocation.copy()
    out[asset] = target

    if not others or others_sum <= 0:
        return _normalize_100(out)

    remaining = max(0.0, 100.0 - target)
    factor = remaining / others_sum if others_sum > 0 else 0
    for k in others:
        out[k] = round(max(out[k], 0.0) * factor, 1)
    return _normalize_100(out)

# ────────────────────────────────────────────────
# ML prediction
# ────────────────────────────────────────────────

def _ensure_model_loaded() -> None:
    if getattr(ml_model, "model", None) is None:
        ml_model.load_and_train_model()


def _predict_portfolio_from_profile(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    _ensure_model_loaded()
    features = [profile.get(col, "") for col in FEATURE_COLUMNS]
    pred = ml_model.model.predict(np.array([features]))[0]
    pred = np.maximum(pred, 0)
    total = float(np.sum(pred))
    if total > 0:
        pred = (pred / total) * 100
    pred = np.round(pred, 1)

    return [
        {
            "name": name,
            "value": float(value),
            "color": color,
            "description": f"Predicted allocation for {name.lower()}",
        }
        for name, value, color in zip(ml_model.ASSET_NAMES, pred, ml_model.ASSET_COLORS)
        if value > 0.5
    ]


def _safer_profile_updates(profile: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    risk = str(profile.get("risk_style", "")).lower().strip()
    prefs = str(profile.get("preferences", "")).strip()

    for old, new in SAFE_RISK_MAP.items():
        if old in risk:
            updates["risk_style"] = new
            break

    if not updates.get("risk_style") and risk:
        updates["risk_style"] = "Conservative"

    if prefs in SAFE_PREF_MAP:
        updates["preferences"] = SAFE_PREF_MAP[prefs]

    return updates

# ────────────────────────────────────────────────
# Groq intent classification
# ────────────────────────────────────────────────

def _parse_with_groq(message: str, allocation: Dict[str, float], profile: Dict[str, Any]) -> ChatToolAction:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is required")

    client = Groq(api_key=api_key)

    allocation_json = json.dumps(allocation, indent=2)

    system_prompt = (
        SYSTEM_PROMPT_TEMPLATE.format(allocation_json=allocation_json)
        + "\n\n"
        + JSON_ONLY_INSTRUCTION
    )

    user_content = json.dumps({
        "message": message,
        "allocation_assets": list(allocation.keys()),
        "profile_fields": list(profile.keys()),
    }, indent=2)

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_tokens=512,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )

        text = completion.choices[0].message.content or "{}"
        parsed_dict = _extract_json(text)
        return ChatToolAction(**parsed_dict)

    except Exception as e:
        logger.exception("Groq call or parsing failed for message: %r", message)
        raise

# ────────────────────────────────────────────────
# Deterministic fallback when LLM fails
# ────────────────────────────────────────────────

def _deterministic_fallback(message: str) -> ChatToolAction:
    lower = re.sub(r"\s+", " ", message.lower()).strip()

    if lower.endswith("?") and not re.search(r"\d", lower):
        return ChatToolAction(
            mode="no_tool",
            reason="Question without numbers → explanation only",
            assistant_reply="Good question! I can explain the current setup.",
        )

    # has_safer = any(word in lower for word in ["safer", "safe", "less risk", "conservative"])
    # has_number = bool(re.search(r"\d+(?:\.\d+)?\s*%", lower))

    # if has_safer and has_number:
    #     deltas = {}
    #     m = re.search(r"(?:reduce|decrease|lower)\s+(\d+(?:\.\d+)?)\s*%?\s*(?:stocks?|equit)", lower)
    #     if m:
    #         deltas["Stocks/ETFs"] = -float(m.group(1))
    #     return ChatToolAction(
    #         mode="both",
    #         reason="Safer intent + numeric change detected",
    #         assistant_reply="Got it — reducing risk and applying your change.",
    #         deltas=deltas,
    #         profile_updates={"risk_style": "Conservative"}
    #     )

    # if has_number:
    #     deltas = {}
    #     for verb, val, asset in re.findall(
    #         r"(reduce|decrease|lower|add|increase|raise)\s+(\d+(?:\.\d+)?)\s*%?\s*([a-z/ ]+)",
    #         lower
    #     ):
    #         sign = -1 if verb in {"reduce", "decrease", "lower"} else 1
    #         # Note: dummy allocation just for name resolution
    #         resolved = _resolve_asset_name(asset.strip(), {"Stocks/ETFs":0, "Bonds":0, "Cryptocurrency":0})
    #         if resolved:
    #             deltas[resolved] = sign * float(val)
    #     if deltas:
    #         return ChatToolAction(
    #             mode="adjust_allocation",
    #             reason="Numeric change detected",
    #             assistant_reply="Applying your requested changes now.",
    #             deltas=deltas
    #         )

    return ChatToolAction(
        mode="no_tool",
        reason="No clear change intent detected",
        assistant_reply="Hey! Tell me how you'd like to adjust your portfolio 😊",
    )

# ────────────────────────────────────────────────
# Core logic functions
# ────────────────────────────────────────────────

def adjust_allocation_core(req: AllocationRequest) -> Dict[str, Any]:
    out = {k: float(v) for k, v in req.current_allocation.items()}

    for raw, target in req.set_targets.items():
        resolved = _resolve_asset_name(raw, out)
        if resolved:
            out = _apply_set_target(out, resolved, float(target))

    if req.deltas:
        resolved_deltas = {}
        for raw, delta in req.deltas.items():
            resolved = _resolve_asset_name(raw, out)
            if resolved:
                resolved_deltas[resolved] = resolved_deltas.get(resolved, 0.0) + float(delta)

        for asset, delta in resolved_deltas.items():
            out[asset] = max(0.0, min(100.0, out.get(asset, 0.0) + delta))

        out = _normalize_100(out)

    return {
        "allocation": out,
        "message": "Applied direct allocation changes and normalized to 100%."
    }


def update_profile_and_repredict_core(req: ProfileRepredictRequest) -> Dict[str, Any]:
    profile = dict(req.profile)
    updates = dict(req.profile_updates)

    if req.force_safer:
        updates.update(_safer_profile_updates(profile))

    profile.update(updates)
    predicted = _predict_portfolio_from_profile(profile)

    return {
        "updated_profile": profile,
        "profile_updates_applied": updates,
        "initial_portfolio": predicted,
        "message": "Updated profile and re-ran full ML prediction."
    }


def route_chat_and_apply_core(req: ChatToolRequest) -> Dict[str, Any]:
    logger.info("New chat request → message: %r", req.message[:120])

    try:
        action = _parse_with_groq(req.message, req.current_allocation, req.profile)
        logger.info("Groq decided → mode: %-22s  reason: %s", action.mode, action.reason)
    except Exception as exc:
        logger.warning("Groq failed → falling back  (%s)", exc)
        action = _deterministic_fallback(req.message)
        logger.info("Fallback mode: %-22s  reason: %s", action.mode, action.reason)

    if action.mode == "no_tool":
        return {
            "mode": action.mode,
            "reason": action.reason,
            "assistant_reply": action.assistant_reply or action.conversational_reply or "No change needed."
        }

    if action.mode == "adjust_allocation":
        adjust = adjust_allocation_core(
            AllocationRequest(
                current_allocation=req.current_allocation,
                deltas=action.deltas,
                set_targets=action.set_targets,
            )
        )
        return {
            "mode": action.mode,
            "reason": action.reason,
            "assistant_reply": action.assistant_reply,
            "adjust_allocation": adjust,
        }

    if action.mode == "update_profile_and_repredict":
        safer = "safer" in req.message.lower() or "conservative" in req.message.lower()
        repredict = update_profile_and_repredict_core(
            ProfileRepredictRequest(
                profile=req.profile,
                profile_updates=action.profile_updates,
                force_safer=safer,
            )
        )
        return {
            "mode": action.mode,
            "reason": action.reason,
            "assistant_reply": action.assistant_reply,
            "update_profile_and_repredict": repredict,
        }

    # both
    adjusted = adjust_allocation_core(
        AllocationRequest(
            current_allocation=req.current_allocation,
            deltas=action.deltas,
            set_targets=action.set_targets,
        )
    )
    safer = "safer" in req.message.lower() or "conservative" in req.message.lower()
    repredict = update_profile_and_repredict_core(
        ProfileRepredictRequest(
            profile=req.profile,
            profile_updates=action.profile_updates,
            force_safer=safer,
        )
    )

    return {
        "mode": action.mode,
        "reason": action.reason,
        "assistant_reply": action.assistant_reply,
        "adjust_allocation": adjusted,
        "update_profile_and_repredict": repredict,
        "order": ["adjust_allocation", "update_profile_and_repredict"],
    }

# ────────────────────────────────────────────────
# FastMCP tool registrations
# ────────────────────────────────────────────────

@mcp.tool()
def adjust_allocation(req: AllocationRequest) -> Dict[str, Any]:
    return adjust_allocation_core(req)


@mcp.tool()
def update_profile_and_repredict(req: ProfileRepredictRequest) -> Dict[str, Any]:
    return update_profile_and_repredict_core(req)


@mcp.tool()
def route_chat_and_apply(req: ChatToolRequest) -> Dict[str, Any]:
    return route_chat_and_apply_core(req)


if __name__ == "__main__":
    logger.info("Starting genz-portfolio-tools MCP server")
    mcp.run()