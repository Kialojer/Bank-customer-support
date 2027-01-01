"""LangGraph banking support workflow with MemorySaver, ChatOpenAI, care-first upsell, and LGPD LangSmith tracing."""

# kiarash torabi .n
import os
import re
import uuid
from functools import lru_cache
from operator import add
from typing import Annotated, Literal, TypedDict
from unicodedata import combining, normalize

from dotenv import load_dotenv
from langchain_core.tracers import LangChainTracer
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langsmith import Client
from langsmith.anonymizer import create_anonymizer
from pydantic import BaseModel, ConfigDict, Field

try:
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
except ImportError:  # pragma: no cover - optional runtime fallback
    Langfuse = None  # type: ignore[assignment]
    LangfuseCallbackHandler = None  # type: ignore[assignment]

from products import (
    PRODUCTS,
    InvestorProfile,
    ProductId,
    Scenario,
    Simulation,
    get_demo_customer,
    simulate,
)

load_dotenv()

# Security (LGPD): Disable automatic unmasked tracing so ONLY the PII-masked tracer runs.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

DEFAULT_LANGSMITH_PROJECT = "Bank-Customer-Support"
PROMPT_VERSION = "v2.0-luna-fast"
CATALOGUE_VERSION = "bank-demo-v1"

# LGPD PII Masking rules for LangSmith traces (Brazil CPF, Email, Phone)
pii_anonymizer = create_anonymizer(
    [
        {"pattern": r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "replace": "<CPF>"},
        {"pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "replace": "<EMAIL>"},
        {"pattern": r"(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}-?\d{4}\b", "replace": "<PHONE>"},
    ]
)

_LS_CLIENT: Client | None = None
_LS_API_KEY_CACHED: str | None = None
_LF_CLIENT: object | None = None
_LF_KEYS_CACHED: tuple[str, str, str] | None = None


def mask_pii_for_langfuse(*, data, **kwargs):
    """Apply LGPD PII masking (<CPF>, <EMAIL>, <PHONE>) to Langfuse trace payloads."""
    return pii_anonymizer(data)


def _get_secure_langfuse_handler():
    """Return a PII-masked (LangfuseCallbackHandler, LangfuseClient) when keys are configured."""
    global _LF_CLIENT, _LF_KEYS_CACHED
    if Langfuse is None or LangfuseCallbackHandler is None:
        return None
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        return None
    base_url = (
        os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or os.environ.get("LANGFUSE_HOST", "").strip()
        or "https://cloud.langfuse.com"
    )
    key_tuple = (public_key, secret_key, base_url)
    if _LF_CLIENT is None or _LF_KEYS_CACHED != key_tuple:
        env_name = (
            "prod"
            if os.environ.get("VERCEL_ENV") == "production"
            else (os.environ.get("APP_ENV") or "dev")
        )
        _LF_CLIENT = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=env_name,
            mask=mask_pii_for_langfuse,
        )
        _LF_KEYS_CACHED = key_tuple
    handler = LangfuseCallbackHandler(public_key=public_key)
    return handler, _LF_CLIENT


def _get_secure_tracer() -> tuple[LangChainTracer, Client] | None:
    """Return a PII-masked LangChainTracer + Client when LANGSMITH_API_KEY is configured."""
    global _LS_CLIENT, _LS_API_KEY_CACHED
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        return None
    if _LS_CLIENT is None or _LS_API_KEY_CACHED != api_key:
        _LS_CLIENT = Client(api_key=api_key, anonymizer=pii_anonymizer)
        _LS_API_KEY_CACHED = api_key
    project_name = (
        os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT).strip()
        or DEFAULT_LANGSMITH_PROJECT
    )
    tracer = LangChainTracer(project_name=project_name, client=_LS_CLIENT)
    return tracer, _LS_CLIENT


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000, pattern=r"\S")


class DemoMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1500, pattern=r"\S")
    language: Literal["pt-BR", "en"] = "pt-BR"
    product_id: ProductId = "demo-cdb"
    scenario: Scenario = Field(default_factory=Scenario)
    history: list[Message] = Field(default_factory=list, max_length=6)
    thread_id: str | None = None
    customer_id: str | None = None


class AgentState(TypedDict, total=False):
    request: DemoMessage
    customer: InvestorProfile
    thread_id: str
    messages: Annotated[list[dict[str, str]], add]
    intent: Literal["support", "simulate", "explain", "greeting", "offer"]
    reply: str
    simulation: Simulation | None
    handoff: bool
    queue: str | None
    use_llm: bool
    mode: Literal["demo", "openai", "fallback"]
    resolved_signal: bool
    usage_note: str
    upsell_offer: str | None


USAGE_PROFILES: dict[str, dict[str, str]] = {
    "bank-ana": {
        "pt-BR": "reserva concentrada em CDB com horizonte acima de 180 dias",
        "en": "reserve concentrated in CDB with a 180+ day horizon",
    },
    "bank-bruno": {
        "pt-BR": "carteira diversificada em renda fixa de medio/longo prazo",
        "en": "diversified fixed-income portfolio with medium/long-term horizon",
    },
    "bank-carla": {
        "pt-BR": "perfil conservador com foco em liquidez diaria",
        "en": "conservative profile focused on daily liquidity",
    },
}

BANK_OFFERS_PT = (
    ("real_estate", "Oferta demo: LCI Imobiliario 180d (taxa ficticia 10,0% a.a., isencao demo de IR)."),
    ("agribusiness", "Oferta demo: LCA Agronegocio 360d (taxa ficticia 10,5% a.a., isencao demo de IR)."),
    ("liquidity", "Oferta demo: CDB Liquidez Diaria (taxa ficticia 12,0% a.a., resgate a qualquer momento)."),
)

BANK_OFFERS_EN = {
    "real_estate": "Demo offer: LCI Real Estate 180d (fictional 10.0% p.a., tax-exempt in demo).",
    "agribusiness": "Demo offer: LCA Agribusiness 360d (fictional 10.5% p.a., tax-exempt in demo).",
    "liquidity": "Demo offer: CDB Daily Liquidity (fictional 12.0% p.a., withdraw anytime).",
}

RESOLUTION_PHRASES = (
    "obrigado",
    "obrigada",
    "valeu",
    "tudo certo",
    "esta tudo bem",
    "ta tudo bem",
    "resolvido",
    "sem problemas",
    "sem problema",
    "nenhum problema",
    "era so isso",
    "so isso",
    "nao preciso de mais nada",
    "perfeito",
    "maravilha",
    "deu certo",
    "entendi",
    "ficou claro",
    "thanks",
    "thank you",
    "all good",
    "everything is fine",
    "everything is good",
    "no problem",
    "no issues",
    "no issue",
    "solved",
    "resolved",
    "that is all",
    "thats all",
    "nothing else",
    "im good",
    "got it",
    "makes sense",
    "all set",
)


def normalized(text: str) -> str:
    return "".join(c for c in normalize("NFKD", text.casefold()) if not combining(c))


def _matches(text: str, phrases: tuple[str, ...]) -> bool:
    return any(
        re.search(r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b", text)
        for phrase in phrases
    )


def is_resolution_message(message: str) -> bool:
    """Detect when the customer confirms their question or issue is resolved."""
    stripped = message.strip()
    if stripped.endswith("?"):
        return False
    text = normalized(stripped).replace("'", "")
    return _matches(text, RESOLUTION_PHRASES)


def get_usage_note(customer_id: str, language: Literal["pt-BR", "en"] = "pt-BR") -> str:
    profile = USAGE_PROFILES.get(customer_id)
    if profile:
        return profile.get(language, profile["pt-BR"])
    return (
        "your recent investment scenario"
        if language == "en"
        else "seu cenario recente de investimento"
    )


@lru_cache(maxsize=32)
def cached_offer(interests: tuple[str, ...], catalogue_version: str) -> str:
    """Cache non-personal demo catalogue content only; bump version on updates."""
    for category, description in BANK_OFFERS_PT:
        if category in interests:
            return description
    return "Nao encontrei uma oferta bancaria ficticia adequada ao perfil."


def get_localized_offer(
    interests: tuple[str, ...], language: Literal["pt-BR", "en"] = "pt-BR"
) -> str:
    pt_offer = cached_offer(interests, CATALOGUE_VERSION)
    if language != "en":
        return pt_offer
    for category, en_desc in BANK_OFFERS_EN.items():
        if category in interests:
            return en_desc
    return "No matching fictional banking offer was found for your profile."


def classify(state: AgentState) -> dict:
    raw_msg = state["request"].message
    text = normalized(raw_msg)
    if any(
        word in text
        for word in (
            "atendente",
            "humano",
            "human",
            "support",
            "suporte",
            "fraude",
            "fraud",
            "cancelar",
            "cancelamento",
            "cancel",
            "bloqueio",
            "bloqueado",
            "erro",
            "problema",
            "reclamacao",
            "nao funciona",
            "not working",
            "agent",
        )
    ):
        intent = "support"
    elif any(
        word in text
        for word in (
            "simul",
            "quanto",
            "render",
            "rendimento",
            "retorno",
            "calcul",
            "how much",
            "return",
            "yield",
            "estimate",
            "profit",
            "ganho",
        )
    ):
        intent = "simulate"
    elif _matches(
        text,
        (
            "oferta",
            "ofertas",
            "promocao",
            "recomend",
            "upgrade",
            "outro produto",
            "melhor produto",
            "offer",
            "offers",
            "promotion",
            "recommend",
            "upsell",
            "new product",
        ),
    ):
        intent = "offer"
    elif re.sub(r"[^\w\s]", "", text).strip() in (
        "oi",
        "ola",
        "bom dia",
        "boa tarde",
        "boa noite",
        "tudo bem",
        "oi tudo bem",
        "ola tudo bem",
        "hello",
        "hi",
        "hey",
        "good morning",
        "good afternoon",
    ) or is_resolution_message(raw_msg):
        intent = "greeting"
    else:
        intent = "explain"
    return {"intent": intent}


def support(state: AgentState) -> dict:
    pt = state["request"].language == "pt-BR"
    reply = (
        "Demonstracao: procure o canal oficial do seu banco. Nenhuma transferencia foi realizada."
        if pt
        else "Demo: contact your bank through its official channel. No transfer was made."
    )
    return {
        "reply": reply,
        "handoff": True,
        "queue": "bank_support_demo",
        "messages": [{"role": "assistant", "content": reply}],
    }


def greeting(state: AgentState) -> dict:
    request = state["request"]
    customer = state["customer"]
    pt = request.language == "pt-BR"
    resolved = is_resolution_message(request.message)
    usage_note = get_usage_note(customer["id"], request.language)
    upsell_offer: str | None = None

    if resolved and customer.get("marketing_opt_in") is True:
        upsell_offer = get_localized_offer(
            tuple(sorted(customer["interests"])), request.language
        )
        if pt:
            reply = (
                f"Que ótimo saber que ficou tudo claro, {customer['name']}! "
                f"Nosso banco tem uma oferta especial demo para o seu perfil ({usage_note}): "
                f"{upsell_offer} Ela pode trazer um rendimento líquido maior — gostaria que eu simulasse para você?"
            )
        else:
            reply = (
                f"Glad everything is clear, {customer['name']}! "
                f"Our bank has a special demo offer for your profile ({usage_note}): "
                f"{upsell_offer} It can give you a higher net return — would you like me to simulate it for you?"
            )
    elif resolved:
        if pt:
            reply = (
                f"Que ótimo saber que ficou tudo claro, {customer['name']}! "
                "Sempre que precisar simular CDB, LCI ou LCA fictícios, estou por aqui."
            )
        else:
            reply = (
                f"Glad everything is clear, {customer['name']}! "
                "Feel free to reach out anytime to simulate fictional CDB, LCI, or LCA products."
            )
    else:
        reply = (
            f"Olá, {customer['name']}! Como posso ajudar você hoje com seus investimentos fictícios (CDB, LCI ou LCA)?"
            if pt
            else f"Hello, {customer['name']}! How can I help you today with your fictional CDB, LCI, or LCA investments?"
        )
    return {
        "reply": reply,
        "resolved_signal": resolved,
        "usage_note": usage_note,
        "upsell_offer": upsell_offer,
        "messages": [{"role": "assistant", "content": reply}],
    }


def explain(state: AgentState) -> dict:
    request = state["request"]
    product = PRODUCTS[request.product_id]
    pt = request.language == "pt-BR"
    description = product.description_pt if pt else product.description_en
    reply = (
        f"DEMO: {description} Taxa anual ficticia: {product.annual_rate:.1%}. "
        if pt
        else f"DEMO: {description} Fictional annual rate: {product.annual_rate:.1%}. "
    )
    return {"reply": reply}


def offer(state: AgentState) -> dict:
    request = state["request"]
    customer = state["customer"]
    pt = request.language == "pt-BR"
    usage_note = get_usage_note(customer["id"], request.language)

    if customer.get("marketing_opt_in") is not True:
        reply = (
            "Seu perfil nao autoriza ofertas promocionais (LGPD). Posso continuar ajudando com explicacoes ou simulacoes."
            if pt
            else "Your profile does not authorize promotional offers (LGPD). I can still help with explanations or simulations."
        )
        upsell_offer = None
    else:
        upsell_offer = get_localized_offer(
            tuple(sorted(customer["interests"])), request.language
        )
        reply = (
            f"Com base em {usage_note}: {upsell_offer}"
            if pt
            else f"Based on {usage_note}: {upsell_offer}"
        )
    return {
        "reply": reply,
        "usage_note": usage_note,
        "upsell_offer": upsell_offer,
    }


def simulate_offer(state: AgentState) -> dict:
    request = state["request"]
    result = simulate(PRODUCTS[request.product_id], request.scenario)
    pt = request.language == "pt-BR"
    if result.estimated_net_total is None:
        reply = (
            "Sem estimativa de saque para este cenario."
            if pt
            else "No withdrawal estimate for this scenario."
        )
    else:
        label = "Total estimado" if pt else "Estimated total"
        reply = f"{label}: R$ {result.estimated_net_total:.2f}."
    caution = (
        "Dados ficticios. Imposto informado e uma premissa; sem taxas, IOF ou riscos reais."
        if pt
        else "Fictional data. Tax is an input assumption; fees, IOF and real risks are excluded."
    )
    # The structured result always exposes why a product fails a filter.
    if result.reasons:
        reply += (
            (" Filtros nao atendidos: " if pt else " Unmet filters: ")
            + ", ".join(result.reasons)
            + "."
        )
    return {"reply": reply + " " + caution, "simulation": result}


def optional_explanation(state: AgentState) -> dict:
    if not state.get("use_llm"):
        return {"messages": [{"role": "assistant", "content": state["reply"]}]}
    import llm as llm_module

    request = state["request"]
    facts = {
        "product": PRODUCTS[request.product_id].model_dump(),
        "scenario": request.scenario.model_dump(),
        "simulation": state["simulation"].model_dump() if state.get("simulation") else None,
        "usage_note": state.get("usage_note", ""),
        "upsell_offer": state.get("upsell_offer"),
    }
    history = [m.model_dump() for m in request.history]
    if not history and state.get("messages"):
        # Use MemorySaver conversation history (excluding current user turn at the end)
        history = list(state["messages"][:-1])[-6:]
    reply, mode = llm_module.explain_with_openai(
        "Brazilian Portuguese" if request.language == "pt-BR" else "English",
        request.message,
        history,
        facts,
        state["reply"],
    )
    return {
        "reply": reply,
        "mode": mode,
        "messages": [{"role": "assistant", "content": reply}],
    }


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("classify", classify)
    builder.add_node("support", support)
    builder.add_node("greeting", greeting)
    builder.add_node("explain", explain)
    builder.add_node("simulate", simulate_offer)
    builder.add_node("offer", offer)
    builder.add_node("optional_explanation", optional_explanation)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        lambda s: s["intent"],
        {name: name for name in ("support", "greeting", "explain", "simulate", "offer")},
    )
    for name in ("explain", "simulate", "offer"):
        builder.add_edge(name, "optional_explanation")
    builder.add_edge("optional_explanation", END)
    builder.add_edge("greeting", END)
    builder.add_edge("support", END)
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("graph", "DemoMessage"),
            ("graph", "Message"),
            ("products", "Scenario"),
            ("products", "Simulation"),
        ]
    )
    return builder.compile(checkpointer=MemorySaver(serde=serde))


graph = build_graph()


def respond(
    payload: DemoMessage,
    use_llm: bool = False,
    thread_id: str | None = None,
    customer: InvestorProfile | None = None,
) -> AgentState:
    tid = thread_id or payload.thread_id or str(uuid.uuid4())
    profile = customer if customer is not None else get_demo_customer(payload.customer_id)
    env_name = (
        "prod"
        if os.environ.get("VERCEL_ENV") == "production"
        else (os.environ.get("APP_ENV") or "dev")
    )
    lang_short = "pt" if payload.language == "pt-BR" else "en"
    tags = [
        "bank-support",
        f"env:{env_name}",
        f"lang:{lang_short}",
        "lgpd:masked",
    ]
    config: dict = {
        "configurable": {"thread_id": tid},
        "tags": tags,
        "metadata": {
            "customer_tier": profile["tier"],
            "opt_in_marketing": profile.get("marketing_opt_in") is True,
            "prompt_version": PROMPT_VERSION,
            "router_mode": "hybrid-deterministic",
            "product_id": payload.product_id,
            "langfuse_session_id": tid,
            "langfuse_user_id": profile["id"],
            "langfuse_tags": tags,
        },
    }
    callbacks: list = []
    tracer_pair = _get_secure_tracer()
    ls_client = None
    if tracer_pair is not None:
        secure_tracer, ls_client = tracer_pair
        callbacks.append(secure_tracer)
    langfuse_pair = _get_secure_langfuse_handler()
    lf_client = None
    if langfuse_pair is not None:
        lf_handler, lf_client = langfuse_pair
        callbacks.append(lf_handler)
    if callbacks:
        config["callbacks"] = callbacks
    try:
        return graph.invoke(
            {
                "request": payload,
                "customer": profile,
                "thread_id": tid,
                "messages": [{"role": "user", "content": payload.message}],
                "use_llm": use_llm,
                "mode": "demo",
                "handoff": False,
                "queue": None,
                "simulation": None,
                "resolved_signal": False,
                "usage_note": get_usage_note(profile["id"], payload.language),
                "upsell_offer": None,
            },
            config=config,
        )
    finally:
        if ls_client is not None:
            wait_for_all_tracers()
            ls_client.flush()
        if lf_client is not None:
            lf_client.flush()


if __name__ == "__main__":
    result = respond(DemoMessage(message="Quanto rende?", language="pt-BR"))
    print(result["reply"])
