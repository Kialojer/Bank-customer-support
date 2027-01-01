# Bank AI Studio · Structured Document Extraction, Schema Validation & LangGraph

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-CC092F?style=for-the-badge&logo=vercel&logoColor=white)](https://bank-customer-support.vercel.app)
[![Integration Tests](https://github.com/Kialojer/Bank-customer-support/actions/workflows/tests.yml/badge.svg)](https://github.com/Kialojer/Bank-customer-support/actions/workflows/tests.yml)

> **Live Interactive Studio (PT-BR / EN):**
> **[https://bank-customer-support.vercel.app](https://bank-customer-support.vercel.app)**

**Kiarash Torabi** — an end-to-end **Financial Document Extraction & Banking Support Studio** powered by **`gpt-6-luna`**, **FastAPI**, **LangGraph**, **Pydantic Schema Validation + Anti-Hallucination Grounding**, **CUAD-style Field-Level Precision/Recall Evals**, and **Dual LGPD-Masked Observability (LangSmith + Langfuse)**.

All products (CDB, LCI, LCA), sample contracts, and rates are 100% fictional.

## Key Capabilities

- **Structured Document & Contract Extraction (`extractor.py`):**
  - Converts messy financial term sheets and commercial contracts (raw text, PDF, or scanned images) into strictly typed JSON (`counterparty_or_issuer`, `document_type`, `effective_date`, `term_days`, `annual_rate_pct`, `minimum_amount_brl`, `tax_exempt`, `termination_clause`).
  - **Two Extraction Modes:** `text_llm` (`pypdf` + `gpt-6-luna` Structured Outputs, `~$0.12 / 1k docs`) vs `multimodal` (`gpt-6-luna` Vision directly on scanned images, `~$0.45 / 1k docs`).
  - **Context Engineering & Robust Normalization:** Domain glossary mapping `carência`, `vencimento`, `a.a./p.a.`, `isento de IR`, written amounts (`mil reais` → `1000.0`), mixed terms (`6 meses` / `2 anos` → days), and mixed dates (`DD/MM/YYYY`, `Month DD, YYYY` → ISO `YYYY-MM-DD`).
  - **Schema Validation & Anti-Hallucination Grounding Guard:** Independent Python validator checks date formats, numeric bounds, and verifies that extracted values & verbatim `evidence_quotes` actually exist in the source text — flagging ungrounded hallucinations automatically.
  - **Zero-Hallucination Calculator Bridge:** Extracted CDB/LCI/LCA terms feed directly into the deterministic Python yield calculator (`products.py`).
- **CUAD-Style Field-Level Evaluation (`eval/contract_eval.py`):**
  - 12 heterogeneous PT-BR & EN financial/commercial contracts with ground-truth annotations.
  - Computes **Precision, Recall, and F1 per field**, **Schema Validity Rate**, **Grounding Score**, **Hallucination Flags**, and **P50/P95 Latency**, displayed in the **CUAD Evals** tab.
- **Fast-Path Banking Support & Dual LGPD Observability:**
  - `gpt-6-luna` (`reasoning_effort="none"`, `store=False`) with 0-LLM Fast-Path for greetings/resolutions.
  - Dual **LangSmith** + **Langfuse** tracing with automatic `<CPF>`, `<EMAIL>`, `<PHONE>` masking and synchronous serverless `flush()`.

## Quickstart & Tests

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Run all 31 integration tests + demo suite + CUAD-style extraction benchmark:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest test_demo.py -v
.\.venv\Scripts\python.exe -m eval.contract_eval
```
