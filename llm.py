"""ChatOpenAI explanation & classification adapter with OPENAI_BASE_URL and deterministic fallback."""

# kiarash t.n
import json
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
VALID_INTENTS = ("support", "simulate", "explain", "greeting", "offer")


def is_llm_configured() -> bool:
    """Return True when OPENAI_API_KEY is present and USE_OPENAI is not explicitly false."""
    if os.getenv("USE_OPENAI", "true").strip().lower() == "false":
        return False
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def get_chat_model(temperature: float = 0.3) -> ChatOpenAI | None:
    """Return a ChatOpenAI instance (auto-traced by LangSmith) when OPENAI_API_KEY is set.

    Supports OPENAI_BASE_URL for local/on-premise OpenAI-compatible servers (Ollama, vLLM).
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    kwargs: dict = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        "timeout": 20,
        "max_retries": 0,
    }
    if base_url:
        kwargs["base_url"] = base_url
    else:
        kwargs["store"] = False
    return ChatOpenAI(**kwargs)


def classify_intent_with_llm(
    message: str,
) -> Literal["support", "simulate", "explain", "greeting", "offer"]:
    """Classify ambiguous messages with ChatOpenAI; falls back to 'explain'."""
    llm = get_chat_model(temperature=0.0)
    if llm is None:
        return "explain"
    try:
        response = llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Classify the banking support message into exactly one word: "
                        "support (fraud, human agent, cancellation, technical error, complaint), "
                        "simulate (yield, return, calculation, liquidity, withdrawal estimate), "
                        "offer (product recommendation, upgrade, promotions, cross-sell), "
                        "greeting (hello, hi, thank you, resolved), or "
                        "explain (product explanation or general question). "
                        "Reply with only the single category word."
                    ),
                },
                {"role": "user", "content": message},
            ]
        )
        raw = str(response.content or "").strip().casefold()
        if raw in VALID_INTENTS:
            return raw  # type: ignore[return-value]
    except Exception:
        pass
    return "explain"


def explain_with_openai(
    language: str,
    message: str,
    history: list[dict],
    facts: dict,
    fallback: str,
) -> tuple[str, Literal["openai", "fallback"]]:
    """Explain grounded deterministic banking facts via ChatOpenAI.

    Keeps provider errors private and always retains the deterministic fallback.
    """
    llm = get_chat_model(temperature=0.3)
    if llm is None:
        return fallback, "fallback"

    upsell_offer = facts.get("upsell_offer")
    usage_note = facts.get("usage_note", "")
    if upsell_offer:
        upsell_rule = (
            f"The customer's need is resolved or they asked for offers, and marketing opt-in is authorized. "
            f"Warmly wrap up and naturally mention this tailored demo offer based on {usage_note}: {upsell_offer}"
        )
    else:
        upsell_rule = (
            "IMPORTANT: Do NOT pitch or mention any upsell, cross-sell, or promotional product right now. "
            "Focus strictly on helping the customer first."
        )

    instructions = (
        f"You are a warm, care-first educational banking demo assistant. Answer only in {language}. "
        "Every product, profile, and rate in the supplied facts is FICTIONAL. "
        "Explain only supplied product facts and Python calculations; never invent rates, "
        "tax laws, guarantees, or real bank offers. No personal investment advice. "
        f"{upsell_rule} "
        "Keep the reply concise (2-3 sentences).\n"
        "Trusted demo facts:\n"
        + json.dumps(facts, ensure_ascii=False)
    )
    messages = [{"role": "system", "content": instructions}, *history, {"role": "user", "content": message}]
    try:
        response = llm.invoke(messages)
        content = str(response.content or "").strip()
        if content:
            return content, "openai"
    except Exception:
        pass
    return fallback, "fallback"
