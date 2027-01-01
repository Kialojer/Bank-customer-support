from __future__ import annotations

import base64
import os
import re
import time
from datetime import datetime
from io import BytesIO
from typing import Any, Literal
from unicodedata import combining, normalize

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field
from pypdf import PdfReader

from llm import DEFAULT_OPENAI_MODEL
from products import Product, Scenario, simulate

MAX_UPLOAD_BYTES = 8_000_000
MAX_PDF_PAGES = 15

# Domain context glossary injected into extraction prompts (Context Engineering).
DOMAIN_GLOSSARY = """
Domain Glossary (Financial & Commercial Contracts):
- carência / lock-up / prazo mínimo de resgate -> lock-up period before redemption (in days)
- vencimento / prazo / term / duration -> total term_days (convert months * 30, years * 365)
- a.a. / p.a. / ao ano / per annum -> annual_rate_pct (percentage number, e.g., 11.5 for 11.5% a.a.)
- aporte mínimo / aplicação mínima / minimum investment -> minimum_amount_brl (numeric float)
- isento de IR / isenção de imposto de renda / tax-exempt -> tax_exempt = true; sujeito a IR / tabela regressiva -> false
- cláusula de rescisão / resgate antecipado / termination for convenience / notice -> termination_clause
- Normalize all dates to ISO YYYY-MM-DD (e.g., 15/06/2027 -> 2027-06-15, March 10, 2027 -> 2027-03-10).
- If a field is NOT explicitly present in the document, return null. NEVER invent values.
""".strip()

EXTRACTION_INSTRUCTIONS = (
    "You are a strict financial and legal document extraction engine. "
    "Extract structured fields ONLY from the provided document. "
    "For every non-null field, copy a short verbatim quote from the document into evidence_quotes. "
    "Return null for any field not explicitly stated.\n\n" + DOMAIN_GLOSSARY
)

SAMPLE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "sample-cdb-term",
        "title": "CDB Term Sheet (Messy PT-BR)",
        "category": "banking_term_sheet",
        "text": (
            "TERMO DE EMISSAO - CDB POS-FIXADO\n"
            "Emissor: Banco Horizonte S.A.\n"
            "Data de inicio: 15/03/2027 | Prazo total: 2 anos (liquidez diaria).\n"
            "Remuneracao contratada: 12,4% a.a. com aporte minimo de R$ 500,00.\n"
            "Tributacao: sujeito a tabela regressiva de IR conforme prazo.\n"
            "Rescisao / Resgate antecipado: permitido a qualquer dia util sem multa."
        ),
    },
    {
        "id": "sample-lci-clause",
        "title": "LCI Real Estate Note (Mixed Units)",
        "category": "banking_term_sheet",
        "text": (
            "CERTIFICADO LCI IMOBILIARIO — Emissor: Credito Sul Financeira\n"
            "Vigencia a partir de 2027-04-01 com carencia e vencimento de 6 meses.\n"
            "Taxa prefixada de 10,25% ao ano. Aplicacao minima de mil reais.\n"
            "Beneficio fiscal: rendimento isento de IR para pessoa fisica.\n"
            "Clausula de rescisao: vedado resgate antecipado antes dos 180 dias."
        ),
    },
    {
        "id": "sample-cuad-msa",
        "title": "CUAD-Style Commercial MSA (EN)",
        "category": "commercial_contract",
        "text": (
            "MASTER SERVICES AGREEMENT\n"
            "Entered into on June 10, 2027 between Meridian Cloud Corp. and Client.\n"
            "Initial Term: This agreement shall remain in effect for 12 months from the Effective Date.\n"
            "Minimum Annual Commitment: R$ 24.000,00 payable in quarterly installments.\n"
            "Termination for Convenience: Either party may terminate with 30 days prior written notice "
            "subject to a 10% early termination fee."
        ),
    },
    {
        "id": "sample-lca-agro",
        "title": "LCA Agribusiness Memo (Written Dates)",
        "category": "banking_term_sheet",
        "text": (
            "Lamina Comercial LCA Agronegocio — Banco Cerrado S.A.\n"
            "Effective date: May 05, 2027. Maturity term: 360 days.\n"
            "Yield: 10.8% p.a. (tax-exempt for individual investors).\n"
            "Minimum ticket: R$ 2.500,00.\n"
            "Termination: Early redemption unavailable prior to maturity date."
        ),
    },
]

_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "janeiro": 1,
    "february": 2,
    "feb": 2,
    "fevereiro": 2,
    "fev": 2,
    "march": 3,
    "mar": 3,
    "marco": 3,
    "april": 4,
    "apr": 4,
    "abril": 4,
    "abr": 4,
    "may": 5,
    "maio": 5,
    "mai": 5,
    "june": 6,
    "jun": 6,
    "junho": 6,
    "july": 7,
    "jul": 7,
    "julho": 7,
    "august": 8,
    "aug": 8,
    "agosto": 8,
    "ago": 8,
    "september": 9,
    "sep": 9,
    "setembro": 9,
    "set": 9,
    "october": 10,
    "oct": 10,
    "outubro": 10,
    "out": 10,
    "november": 11,
    "nov": 11,
    "novembro": 11,
    "december": 12,
    "dec": 12,
    "dezembro": 12,
    "dez": 12,
}


class EvidenceItem(BaseModel):
    field: str
    quote: str


class RawContractExtraction(BaseModel):
    counterparty_or_issuer: str | None = None
    document_type: Literal["CDB", "LCI", "LCA", "commercial_contract", "other"] = "other"
    effective_date: str | None = None
    term_days: int | None = None
    annual_rate_pct: float | None = None
    minimum_amount_brl: float | None = None
    tax_exempt: bool | None = None
    termination_clause: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ExtractedContract(BaseModel):
    counterparty_or_issuer: str | None = None
    document_type: Literal["CDB", "LCI", "LCA", "commercial_contract", "other"] = "other"
    effective_date: str | None = None
    term_days: int | None = None
    annual_rate_pct: float | None = None
    minimum_amount_brl: float | None = None
    tax_exempt: bool | None = None
    termination_clause: str | None = None


class GroundingFlag(BaseModel):
    field: str
    value: Any
    reason: str


class ExtractionResult(BaseModel):
    mode: Literal["text_llm", "multimodal", "deterministic_fallback"]
    model: str
    extracted: ExtractedContract
    evidence_quotes: dict[str, str]
    schema_valid: bool
    validation_errors: list[str]
    hallucination_flags: list[GroundingFlag]
    grounding_score: float
    latency_ms: float
    estimated_cost_usd: float
    simulation_preview: dict[str, Any] | None = None


def _norm(text: str) -> str:
    folded = normalize("NFKD", text.casefold())
    return "".join(ch for ch in folded if not combining(ch))


def _parse_number(raw: str) -> float | None:
    cleaned = raw.strip().replace(" ", "")
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts[-1]) == 3 and len(parts[0]) <= 3:
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(",", ".")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts[-1]) == 3 and len(parts[0]) <= 3:
            cleaned = cleaned.replace(".", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def normalize_iso_date(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    val = raw.strip()
    m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", val)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m_br = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", val)
    if m_br:
        d, mo, y = int(m_br.group(1)), int(m_br.group(2)), int(m_br.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    low = _norm(val)
    m_en = re.search(r"\b([a-z]+)\s+(\d{1,2}),?\s+(\d{4})\b", low)
    if m_en and m_en.group(1) in _MONTHS:
        mo, d, y = _MONTHS[m_en.group(1)], int(m_en.group(2)), int(m_en.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m_pt = re.search(r"\b(\d{1,2})\s+de\s+([a-z]+)\s+de\s+(\d{4})\b", low)
    if m_pt and m_pt.group(2) in _MONTHS:
        d, mo, y = int(m_pt.group(1)), _MONTHS[m_pt.group(2)], int(m_pt.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


def extract_text_from_pdf(data: bytes) -> str:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds 8 MB limit.")
    if not data.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF header.")
    reader = PdfReader(BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")
    if not 1 <= len(reader.pages) <= MAX_PDF_PAGES:
        raise ValueError(f"PDF must have 1 to {MAX_PDF_PAGES} pages.")
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in pages if p)
    if not text:
        raise ValueError("No readable text in PDF; upload an image scan to use multimodal mode.")
    return text


def deterministic_extract(text: str) -> tuple[RawContractExtraction, dict[str, str]]:
    norm_txt = _norm(text)
    evidence: dict[str, str] = {}

    doc_type: Literal["CDB", "LCI", "LCA", "commercial_contract", "other"] = "other"
    for label, pattern in (
        ("LCI", r"\blci\b"),
        ("LCA", r"\blca\b"),
        ("CDB", r"\bcdb\b"),
        (
            "commercial_contract",
            r"\b(?:master services agreement|service agreement|contrato comercial|supply agreement|subscription agreement|saas agreement|agreement)\b",
        ),
    ):
        m = re.search(pattern, norm_txt)
        if m:
            doc_type = label  # type: ignore[assignment]
            evidence["document_type"] = text[max(0, m.start() - 10) : min(len(text), m.end() + 25)].strip()
            break

    issuer: str | None = None
    issuer_patterns = (
        r"(?:emissor|issuer|instituicao|banco emissor)\s*[:\-–]\s*([^\n|.;]+)",
        r"between\s+([A-Z][A-Za-z0-9 &.,'-]{2,55}?)\s+(?:and|&)\b",
        r"entre\s+([A-Z][A-Za-z0-9 &.,'-]{2,55}?)\s+e\b",
        r"[—–\-]\s*((?:Banco|Credito|Caixa|Itau|Bradesco|Santander)[A-Za-z0-9 .&-]{2,45})",
    )
    for pat in issuer_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            issuer = m.group(1).strip(" .,:;-")
            evidence["counterparty_or_issuer"] = m.group(0).strip()
            break

    eff_date: str | None = None
    date_patterns = (
        r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2},?\s+\d{4}\b",
        r"\b\d{1,2}\s+de\s+[a-zç]+\s+de\s+\d{4}\b",
    )
    for pat in date_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            parsed = normalize_iso_date(m.group(0))
            if parsed:
                eff_date = parsed
                evidence["effective_date"] = m.group(0).strip()
                break

    term_days: int | None = None
    term_patterns = (
        (r"\b(\d+)\s*(?:dias|days)\b", 1),
        (r"\b(\d+)\s*(?:meses|months|mes)\b", 30),
        (r"\b(\d+)\s*(?:anos|years|ano|year)\b", 365),
        (r"\b(?:seis meses|half a year)\b", 180),
        (r"\b(?:um ano|one year)\b", 365),
    )
    for pat, mult in term_patterns:
        for m in re.finditer(pat, norm_txt):
            # Ignore notice periods like "30 days prior written notice" when searching main term.
            window = norm_txt[max(0, m.start() - 25) : min(len(norm_txt), m.end() + 25)]
            if any(k in window for k in ("notice", "aviso", "rescis", "terminat", "multa")):
                continue
            term_days = int(m.group(1)) * mult if m.lastindex else mult
            evidence["term_days"] = text[m.start() : m.end()].strip()
            break
        if term_days is not None:
            break

    annual_rate: float | None = None
    m_rate = re.search(
        r"(\d+(?:[.,]\d{1,2})?)\s*%\s*(?:a\.a\.|p\.a\.|ao ano|per annum|anual|annual)",
        norm_txt,
    )
    if m_rate:
        annual_rate = _parse_number(m_rate.group(1))
        evidence["annual_rate_pct"] = text[m_rate.start() : m_rate.end()].strip()

    min_amount: float | None = None
    m_amt = re.search(
        r"(?:minimo|minima|minimum|aporte|ticket|commitment)[^0-9\n]{0,30}(?:r\$\s*|brl\s*|usd\s*)?(\d+(?:[.,]\d{3})*(?:[.,]\d{1,2})?)",
        norm_txt,
    )
    if m_amt:
        min_amount = _parse_number(m_amt.group(1))
        evidence["minimum_amount_brl"] = text[m_amt.start() : m_amt.end()].strip()
    elif re.search(r"\bmil\s+reais\b|\bone thousand\b", norm_txt):
        min_amount = 1000.0
        evidence["minimum_amount_brl"] = "mil reais"

    tax_exempt: bool | None = None
    m_tax_free = re.search(r"\b(?:isento de ir|isencao de ir|tax[- ]exempt|free of income tax)\b", norm_txt)
    m_taxed = re.search(r"\b(?:tabela regressiva de ir|sujeito a ir|subject to income tax|taxable)\b", norm_txt)
    if m_tax_free:
        tax_exempt = True
        evidence["tax_exempt"] = text[m_tax_free.start() : m_tax_free.end()].strip()
    elif m_taxed:
        tax_exempt = False
        evidence["tax_exempt"] = text[m_taxed.start() : m_taxed.end()].strip()

    termination: str | None = None
    for line in text.splitlines():
        low_line = _norm(line)
        if any(k in low_line for k in ("rescis", "terminat", "resgate antecipado", "early redemption", "cancellation", "cancelamento")):
            termination = line.strip()
            evidence["termination_clause"] = termination
            break

    raw = RawContractExtraction(
        counterparty_or_issuer=issuer,
        document_type=doc_type,
        effective_date=eff_date,
        term_days=term_days,
        annual_rate_pct=annual_rate,
        minimum_amount_brl=min_amount,
        tax_exempt=tax_exempt,
        termination_clause=termination,
        evidence=[EvidenceItem(field=k, quote=v) for k, v in evidence.items()],
    )
    return raw, evidence


def validate_and_ground(
    raw: RawContractExtraction, source_text: str | None
) -> tuple[ExtractedContract, dict[str, str], list[str], list[GroundingFlag], float]:
    errors: list[str] = []
    flags: list[GroundingFlag] = []
    quotes = {item.field: item.quote.strip() for item in raw.evidence if item.quote.strip()}

    iso_date: str | None = None
    if raw.effective_date is not None:
        iso_date = normalize_iso_date(raw.effective_date)
        if iso_date is None:
            errors.append(f"effective_date '{raw.effective_date}' is not a valid date.")

    term_days = raw.term_days
    if term_days is not None and not (1 <= term_days <= 36500):
        errors.append(f"term_days '{term_days}' is out of allowed bounds (1..36500).")
        term_days = None

    rate = raw.annual_rate_pct
    if rate is not None and not (0.0 <= rate <= 50.0):
        errors.append(f"annual_rate_pct '{rate}' is outside realistic range (0..50%).")
        rate = None

    min_amt = raw.minimum_amount_brl
    if min_amt is not None and not (1.0 <= min_amt <= 100_000_000.0):
        errors.append(f"minimum_amount_brl '{min_amt}' is out of range.")
        min_amt = None

    cleaned = ExtractedContract(
        counterparty_or_issuer=raw.counterparty_or_issuer.strip() if raw.counterparty_or_issuer else None,
        document_type=raw.document_type,
        effective_date=iso_date,
        term_days=term_days,
        annual_rate_pct=round(float(rate), 4) if rate is not None else None,
        minimum_amount_brl=round(float(min_amt), 2) if min_amt is not None else None,
        tax_exempt=raw.tax_exempt,
        termination_clause=raw.termination_clause.strip() if raw.termination_clause else None,
    )

    checked_fields = 0
    grounded_fields = 0
    if source_text:
        norm_src = _norm(source_text)
        src_digits = re.sub(r"[^\d]", "", norm_src)

        for field_name in (
            "counterparty_or_issuer",
            "effective_date",
            "term_days",
            "annual_rate_pct",
            "minimum_amount_brl",
            "termination_clause",
        ):
            val = getattr(cleaned, field_name)
            if val is None:
                continue
            checked_fields += 1
            quote = quotes.get(field_name, "")
            is_grounded = False

            if quote and _norm(quote)[:24] in norm_src:
                is_grounded = True
            elif field_name == "counterparty_or_issuer":
                generic = {"banco", "bank", "ltda", "corp", "inc", "financeira", "credito"}
                all_toks = re.findall(r"[a-z0-9]{3,}", _norm(str(val)))
                distinctive = [t for t in all_toks if t not in generic] or all_toks
                is_grounded = bool(distinctive) and all(t in norm_src for t in distinctive)
            elif field_name == "effective_date":
                year = str(val)[:4]
                is_grounded = year in norm_src
            elif field_name == "term_days":
                candidates = {str(val), str(val // 30), str(val // 365)}
                is_grounded = any(c != "0" and c in norm_src for c in candidates) or any(
                    w in norm_src for w in ("seis meses", "um ano", "one year", "half a year")
                )
            elif field_name == "annual_rate_pct":
                num_str = f"{val:g}"
                is_grounded = (num_str in norm_src) or (num_str.replace(".", ",") in norm_src)
            elif field_name == "minimum_amount_brl":
                int_part = str(int(val))
                is_grounded = (
                    (int_part in src_digits)
                    or (val == 1000.0 and ("mil" in norm_src or "thousand" in norm_src))
                )
            elif field_name == "termination_clause":
                tokens = [t for t in _norm(str(val)).split() if len(t) >= 4]
                is_grounded = sum(1 for t in tokens if t in norm_src) >= max(1, min(2, len(tokens)))

            if is_grounded:
                grounded_fields += 1
            else:
                flags.append(
                    GroundingFlag(
                        field=field_name,
                        value=val,
                        reason="Extracted value or quote could not be verified in source text.",
                    )
                )

    score = round(grounded_fields / checked_fields, 4) if checked_fields else 1.0
    return cleaned, quotes, errors, flags, score


def _simulation_preview(contract: ExtractedContract) -> dict[str, Any] | None:
    if contract.annual_rate_pct is None or contract.term_days is None:
        return None
    if contract.document_type not in ("CDB", "LCI", "LCA"):
        return None
    rate_dec = contract.annual_rate_pct / 100.0
    minimum = contract.minimum_amount_brl or 100.0
    days = min(max(contract.term_days, 1), 730)
    amount = max(5000.0, minimum)
    tax = 0.0 if contract.tax_exempt else 0.15
    prod_id: Literal["demo-cdb", "demo-lci", "demo-lca"] = (
        "demo-lci"
        if contract.document_type == "LCI"
        else "demo-lca"
        if contract.document_type == "LCA"
        else "demo-cdb"
    )
    temp_product = Product(
        id=prod_id,
        name=f"{contract.document_type} ({contract.counterparty_or_issuer or 'Extracted'})",
        annual_rate=rate_dec,
        minimum=minimum,
        lock_days=0 if contract.document_type == "CDB" else days,
        maturity_days=days,
        tax_exempt_demo=bool(contract.tax_exempt),
        description_pt="Simulacao automatica a partir do contrato extraido.",
        description_en="Automatic simulation from extracted contract.",
    )
    sim = simulate(
        temp_product,
        Scenario(
            amount=amount,
            days=days,
            assumed_tax_rate=tax,
            needs_daily_liquidity=(contract.document_type == "CDB"),
        ),
    )
    return sim.model_dump()


def extract_contract(
    *,
    text: str | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    mode: Literal["text_llm", "multimodal"] = "text_llm",
) -> ExtractionResult:
    t0 = time.perf_counter()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    use_openai = os.getenv("USE_OPENAI", "true").strip().lower() != "false" and bool(api_key)
    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    raw: RawContractExtraction | None = None
    actual_mode: Literal["text_llm", "multimodal", "deterministic_fallback"] = mode
    est_cost = 0.0

    if use_openai:
        client_kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 30, "max_retries": 0}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        req_kwargs: dict[str, Any] = {
            "model": model,
            "store": False,
            "max_output_tokens": 500,
            "instructions": EXTRACTION_INSTRUCTIONS,
            "text_format": RawContractExtraction,
        }
        if model.startswith("gpt-6"):
            req_kwargs["reasoning"] = {"effort": "none"}
        else:
            req_kwargs["temperature"] = 0

        try:
            if mode == "multimodal" and image_bytes:
                b64 = base64.b64encode(image_bytes).decode("ascii")
                req_kwargs["input"] = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Extract all structured contract fields from this scanned document image.",
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:{image_mime};base64,{b64}",
                            },
                        ],
                    }
                ]
                est_cost = 0.00045
            else:
                req_kwargs["input"] = f"Document text:\n{text or ''}"
                est_cost = round(max(0.00005, (len(text or "") / 4) * 0.0000001 + 0.0001), 6)

            response = client.responses.parse(**req_kwargs)
            raw = response.output_parsed
        except (OpenAIError, Exception):
            raw = None

    if raw is None:
        actual_mode = "deterministic_fallback"
        model = "deterministic-parser"
        raw, _ = deterministic_extract(text or "")
        est_cost = 0.0

    cleaned, quotes, errors, flags, grounding_score = validate_and_ground(raw, text)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return ExtractionResult(
        mode=actual_mode,
        model=model,
        extracted=cleaned,
        evidence_quotes=quotes,
        schema_valid=(len(errors) == 0),
        validation_errors=errors,
        hallucination_flags=flags,
        grounding_score=grounding_score,
        latency_ms=latency_ms,
        estimated_cost_usd=est_cost,
        simulation_preview=_simulation_preview(cleaned),
    )
