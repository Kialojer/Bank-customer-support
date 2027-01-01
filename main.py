"""FastAPI ingress with interactive two-panel UI, LangGraph banking demo, and LangSmith diagnostics."""
# kiarash
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from extractor import (
    MAX_UPLOAD_BYTES,
    SAMPLE_DOCUMENTS,
    ExtractionResult,
    extract_contract,
    extract_text_from_pdf,
)

from graph import (
    CATALOGUE_VERSION,
    DEFAULT_LANGSMITH_PROJECT,
    DemoMessage,
    _get_secure_langfuse_handler,
    _get_secure_tracer,
    get_localized_offer,
    get_usage_note,
    is_resolution_message,
    respond,
)
from llm import is_llm_configured
from products import (
    DEMO_CUSTOMERS,
    PRODUCTS,
    Product,
    ProductId,
    Scenario,
    Simulation,
    get_demo_customer,
)

app = FastAPI(title="Bank Customer Support & Document Extraction Studio", version="3.0.0")

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"
LATEST_EVAL_PATH = BASE_DIR / "eval" / "results" / "latest.json"

INTENT_META = {
    "pt-BR": {
        "support": {
            "label": "Suporte & Segurança / Fraude",
            "department": "Atendimento Especializado (Handoff Humano)",
        },
        "simulate": {
            "label": "Simulação Financeira",
            "department": "Calculadora Determinística (Python)",
        },
        "explain": {
            "label": "Educação & Detalhes do Produto",
            "department": "Catálogo Bancário Fictício",
        },
        "offer": {
            "label": "Ofertas & Cross-Sell",
            "department": "Comercial / Recomendação (LGPD)",
        },
        "greeting": {
            "label": "Boas-Vindas & Fechamento",
            "department": "Autoatendimento / Relacionamento",
        },
    },
    "en": {
        "support": {
            "label": "Support & Fraud Safety",
            "department": "Specialized Care (Human Handoff)",
        },
        "simulate": {
            "label": "Financial Simulation",
            "department": "Deterministic Calculator (Python)",
        },
        "explain": {
            "label": "Product Education",
            "department": "Fictional Banking Catalogue",
        },
        "offer": {
            "label": "Offers & Cross-Sell",
            "department": "Commercial / LGPD Recommendation",
        },
        "greeting": {
            "label": "Greeting & Resolution",
            "department": "Self-Service / Customer Care",
        },
    },
}


class DemoReply(BaseModel):
    demo: bool = True
    thread_id: str
    product_id: str
    intent: str
    reply: str
    mode: Literal["demo", "openai", "fallback"]
    handoff: bool
    queue: str | None
    simulation: Simulation | None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1500, pattern=r"\S")
    language: Literal["pt-BR", "en"] = "pt-BR"
    product_id: ProductId = "demo-cdb"
    scenario: Scenario = Field(default_factory=Scenario)
    customer_id: str | None = None
    thread_id: str | None = None


class ExtractTextRequest(BaseModel):
    text: str = Field(min_length=10, max_length=15000)
    mode: Literal["text_llm", "multimodal"] = "text_llm"


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "mode": "fictional-demo",
        "llm_enabled": is_llm_configured(),
    }


@app.get("/api/observability")
def observability_status() -> dict:
    """Safe non-secret diagnostic for OpenAI and LGPD-masked LangSmith connectivity."""
    openai_ok = is_llm_configured()
    ls_key_present = bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    ls_project = (
        os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT).strip()
        or DEFAULT_LANGSMITH_PROJECT
    )
    ls_endpoint = os.environ.get(
        "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
    ).strip()
    ls_status = "not_configured"
    ls_projects_found: list[str] = []
    if ls_key_present:
        pair = _get_secure_tracer()
        if pair is not None:
            _, client = pair
            try:
                projects = list(client.list_projects(limit=5))
                ls_projects_found = [p.name for p in projects]
                ls_status = "connected"
            except Exception as exc:
                ls_status = f"error: {type(exc).__name__}: {str(exc)[:180]}"
    lf_key_present = bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    )
    lf_base_url = (
        os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or os.environ.get("LANGFUSE_HOST", "").strip()
        or "https://cloud.langfuse.com"
    )
    lf_status = "not_configured"
    if lf_key_present:
        lf_pair = _get_secure_langfuse_handler()
        if lf_pair is not None:
            _, lf_client = lf_pair
            try:
                lf_status = "connected" if lf_client.auth_check() else "auth_failed"
            except Exception as exc:
                lf_status = f"error: {type(exc).__name__}: {str(exc)[:180]}"
    return {
        "openai_configured": openai_ok,
        "langsmith_configured": ls_key_present,
        "langsmith_project": ls_project,
        "langsmith_endpoint": ls_endpoint,
        "langsmith_status": ls_status,
        "langsmith_projects_sample": ls_projects_found,
        "langfuse_configured": lf_key_present,
        "langfuse_base_url": lf_base_url,
        "langfuse_status": lf_status,
        "lgpd_pii_masking": True,
        "masked_entities": ["<CPF>", "<EMAIL>", "<PHONE>"],
    }


@app.get("/products", response_model=list[Product])
def products() -> list[Product]:
    return list(PRODUCTS.values())


@app.get("/api/extract/samples")
def list_extraction_samples() -> dict[str, Any]:
    return {"samples": SAMPLE_DOCUMENTS}


@app.post("/api/extract", response_model=ExtractionResult)
def extract_from_text(payload: ExtractTextRequest) -> ExtractionResult:
    return extract_contract(text=payload.text, mode=payload.mode)


@app.post("/api/extract/file", response_model=ExtractionResult)
def extract_from_file(
    file: Annotated[UploadFile, File()],
    mode: Annotated[Literal["text_llm", "multimodal"], Form()] = "text_llm",
) -> ExtractionResult:
    filename = (file.filename or "").lower()
    try:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        file.file.close()

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds 8 MB limit.")

    if filename.endswith(".pdf"):
        try:
            text = extract_text_from_pdf(data)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return extract_contract(text=text, mode="text_llm")

    if filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
        mime = "image/png" if filename.endswith(".png") else "image/webp" if filename.endswith(".webp") else "image/jpeg"
        return extract_contract(image_bytes=data, image_mime=mime, mode="multimodal")

    if filename.endswith(".txt"):
        text = data.decode("utf-8", errors="ignore").strip()
        if len(text) < 10:
            raise HTTPException(422, "Text file is too short to extract.")
        return extract_contract(text=text, mode=mode)

    raise HTTPException(422, "Upload a .pdf, .txt, .png, .jpg, or .webp document.")


@app.get("/api/eval")
def latest_extraction_eval() -> dict[str, Any]:
    if not LATEST_EVAL_PATH.is_file():
        return {"available": False}
    try:
        report = json.loads(LATEST_EVAL_PATH.read_text(encoding="utf-8"))
        return {"available": True, "report": report}
    except (OSError, json.JSONDecodeError):
        return {"available": False}


@app.get("/api/customers")
def list_customers() -> dict:
    llm_mode = "openai" if is_llm_configured() else "deterministic"
    return {
        "customers": deepcopy(DEMO_CUSTOMERS),
        "products": [p.model_dump() for p in PRODUCTS.values()],
        "llm_mode": llm_mode,
    }


@app.post("/webhook/demo", response_model=DemoReply)
def demo_webhook(payload: DemoMessage) -> DemoReply:
    use_llm = is_llm_configured()
    result = respond(payload, use_llm=use_llm)
    return DemoReply(
        thread_id=result["thread_id"],
        product_id=payload.product_id,
        intent=result["intent"],
        reply=result["reply"],
        mode=result["mode"],
        handoff=result["handoff"],
        queue=result["queue"],
        simulation=result["simulation"],
    )


@app.post("/api/chat")
def interactive_chat(payload: ChatRequest) -> dict:
    t0 = time.perf_counter()
    customer = get_demo_customer(payload.customer_id)
    demo_msg = DemoMessage(
        message=payload.message,
        language=payload.language,
        product_id=payload.product_id,
        scenario=payload.scenario,
        thread_id=payload.thread_id,
        customer_id=customer["id"],
    )
    use_llm = is_llm_configured()
    result = respond(
        demo_msg,
        use_llm=use_llm,
        thread_id=payload.thread_id,
        customer=customer,
    )

    lang = payload.language
    intent = result["intent"]
    handoff = bool(result["handoff"])
    resolved_signal = bool(result.get("resolved_signal")) or is_resolution_message(
        payload.message
    )
    usage_note = result.get("usage_note") or get_usage_note(customer["id"], lang)
    ready_for_upsell = (intent == "offer") or (resolved_signal and not handoff)

    if handoff:
        upsell = {
            "show": True,
            "eligible": False,
            "reason": "handoff_priority",
            "title": (
                "Upsell Paused — Care Comes First"
                if lang == "en"
                else "Upsell Pausado — Cuidado em Primeiro Lugar"
            ),
            "message": (
                "Because there is a support, cancellation, or fraud concern, we prioritize human care (handoff) instead of pushing offers."
                if lang == "en"
                else "Como há uma demanda de suporte, cancelamento ou segurança, priorizamos o atendimento humano (handoff) sem empurrar ofertas."
            ),
        }
    elif not ready_for_upsell:
        upsell = {
            "show": False,
            "eligible": False,
            "reason": "awaiting_resolution",
            "title": (
                "Upsell Held — Listening First"
                if lang == "en"
                else "Upsell em Espera — Primeiro Resolver"
            ),
            "message": (
                "We don't push offers on greetings or during active questions. Once the customer confirms everything is clear, we present a profile-based offer."
                if lang == "en"
                else "Não empurramos ofertas em saudações ou dúvidas em andamento. Só após o cliente confirmar que ficou tudo claro, sugerimos uma opção sob medida."
            ),
        }
    elif customer.get("marketing_opt_in") is not True:
        upsell = {
            "show": True,
            "eligible": False,
            "reason": "lgpd_no_consent",
            "title": (
                "Upsell Blocked — LGPD Compliance"
                if lang == "en"
                else "Upsell Bloqueado — Conformidade LGPD"
            ),
            "message": (
                "Customer profile has no marketing consent (marketing_opt_in = false). Offer catalogue was not accessed."
                if lang == "en"
                else "Perfil sem consentimento de marketing (marketing_opt_in = false). Catálogo de ofertas não acessado."
            ),
        }
    else:
        offer_text = result.get("upsell_offer") or get_localized_offer(
            tuple(sorted(customer["interests"])), lang
        )
        upsell = {
            "show": True,
            "eligible": True,
            "reason": (
                "post_resolution_usage_match"
                if resolved_signal
                else "requested_offer_match"
            ),
            "title": (
                "Profile-Based Product Recommendation"
                if lang == "en"
                else "Oferta Baseada no Seu Perfil"
            ),
            "usage_note": usage_note,
            "message": (
                f"Based on {usage_note}: {offer_text}"
                if lang == "en"
                else f"Com base em {usage_note}: {offer_text}"
            ),
            "catalogue_version": CATALOGUE_VERSION,
        }

    trace_nodes = ["start", "profile", "classify", intent]
    if intent == "support":
        trace_nodes.append("handoff")
    if intent == "simulate":
        trace_nodes.append("calculator")
    if upsell["eligible"]:
        trace_nodes.append("cache")
    if intent != "support":
        trace_nodes.append("llm")
    if upsell["show"]:
        trace_nodes.append("upsell")
    trace_nodes.append("end")

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    llm_mode = "openai" if is_llm_configured() else "deterministic"
    meta = INTENT_META[lang].get(intent, {"label": intent, "department": intent})
    sim = result.get("simulation")

    return {
        "thread_id": result["thread_id"],
        "language": lang,
        "customer": customer,
        "product_id": payload.product_id,
        "product": PRODUCTS[payload.product_id].model_dump(),
        "intent": intent,
        "intent_label": meta["label"],
        "department": meta["department"],
        "reply": result["reply"],
        "mode": result["mode"],
        "handoff": handoff,
        "queue": result["queue"],
        "simulation": sim.model_dump() if sim else None,
        "upsell": upsell,
        "trace_nodes": trace_nodes,
        "llm_mode": llm_mode,
        "latency_ms": latency_ms,
    }
