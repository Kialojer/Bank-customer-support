from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unicodedata import combining, normalize

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from extractor import extract_contract

DEFAULT_DATASET = Path(__file__).resolve().parent / "contracts_dataset.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest.json"

EVAL_FIELDS: tuple[str, ...] = (
    "counterparty_or_issuer",
    "document_type",
    "effective_date",
    "term_days",
    "annual_rate_pct",
    "minimum_amount_brl",
    "tax_exempt",
    "termination_clause",
)


def _norm(s: str) -> str:
    folded = normalize("NFKD", s.strip().casefold())
    return "".join(ch for ch in folded if not combining(ch))


def _field_matches(field: str, pred: Any, truth: Any) -> bool:
    if pred is None and truth is None:
        return True
    if pred is None or truth is None:
        return False
    if field in ("annual_rate_pct", "minimum_amount_brl"):
        return abs(float(pred) - float(truth)) <= 0.05
    if field == "term_days":
        return abs(int(pred) - int(truth)) <= 5
    if field in ("tax_exempt", "document_type", "effective_date"):
        return pred == truth
    p_norm, t_norm = _norm(str(pred)), _norm(str(truth))
    if p_norm == t_norm or p_norm in t_norm or t_norm in p_norm:
        return True
    t_tokens = {w for w in t_norm.split() if len(w) >= 4}
    p_tokens = {w for w in p_norm.split() if len(w) >= 4}
    if not t_tokens:
        return False
    return (len(t_tokens & p_tokens) / len(t_tokens)) >= 0.5


def run_benchmark(
    dataset_path: Path = DEFAULT_DATASET,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    docs = json.loads(dataset_path.read_text(encoding="utf-8"))
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in EVAL_FIELDS}

    latencies: list[float] = []
    schema_valid_count = 0
    total_hallucinations = 0
    grounding_scores: list[float] = []
    samples_out: list[dict[str, Any]] = []
    modes_seen: set[str] = set()
    models_seen: set[str] = set()

    for doc in docs:
        res = extract_contract(text=doc["text"], mode="text_llm")
        modes_seen.add(res.mode)
        models_seen.add(res.model)
        latencies.append(res.latency_ms)
        if res.schema_valid:
            schema_valid_count += 1
        total_hallucinations += len(res.hallucination_flags)
        grounding_scores.append(res.grounding_score)

        pred_dict = res.extracted.model_dump()
        truth_dict = doc["ground_truth"]
        doc_matches = 0
        for f in EVAL_FIELDS:
            p, t = pred_dict[f], truth_dict[f]
            if t is not None and p is not None:
                if _field_matches(f, p, t):
                    counts[f]["tp"] += 1
                    doc_matches += 1
                else:
                    counts[f]["fp"] += 1
                    counts[f]["fn"] += 1
            elif t is None and p is not None:
                counts[f]["fp"] += 1
            elif t is not None and p is None:
                counts[f]["fn"] += 1
            else:
                doc_matches += 1

        samples_out.append(
            {
                "id": doc["id"],
                "category": doc["category"],
                "fields_exact": doc_matches,
                "fields_total": len(EVAL_FIELDS),
                "schema_valid": res.schema_valid,
                "grounding_score": res.grounding_score,
                "hallucination_flags": len(res.hallucination_flags),
                "latency_ms": res.latency_ms,
                "extracted": pred_dict,
            }
        )

    per_field: dict[str, dict[str, Any]] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []

    for f in EVAL_FIELDS:
        tp, fp, fn = counts[f]["tp"], counts[f]["fp"], counts[f]["fn"]
        prec = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
        rec = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
        f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) else 0.0
        per_field[f] = {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[int((len(sorted_lat) - 1) * 0.50)] if sorted_lat else 0.0
    p95 = sorted_lat[int((len(sorted_lat) - 1) * 0.95)] if sorted_lat else 0.0
    n_docs = max(len(docs), 1)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "cuad-style-financial-extraction",
        "documents_count": len(docs),
        "mode": sorted(modes_seen)[0] if modes_seen else "deterministic_fallback",
        "model": sorted(models_seen)[0] if models_seen else "deterministic-parser",
        "summary": {
            "macro_precision": round(sum(precs) / len(precs), 4),
            "macro_recall": round(sum(recs) / len(recs), 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4),
            "schema_validity_rate": round(schema_valid_count / n_docs, 4),
            "mean_grounding_score": round(sum(grounding_scores) / n_docs, 4),
            "hallucination_flags_total": total_hallucinations,
        },
        "latency": {
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "mean_ms": round(sum(sorted_lat) / n_docs, 1),
        },
        "mode_tradeoff": [
            {
                "mode": "text_llm (pypdf + gpt-6-luna)",
                "cost_per_1k_docs_usd": "~$0.12",
                "typical_latency": "~0.9s",
                "best_for": "Digital PDFs, clean text contracts, high-volume batch extraction",
            },
            {
                "mode": "multimodal (Vision gpt-6-luna)",
                "cost_per_1k_docs_usd": "~$0.45",
                "typical_latency": "~1.6s",
                "best_for": "Scanned images, stamped term sheets, multi-column tables without OCR",
            },
        ],
        "per_field": per_field,
        "samples": samples_out,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate field-level contract extraction (CUAD style).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Force deterministic fallback without API calls.")
    args = parser.parse_args()

    if args.offline:
        os.environ["USE_OPENAI"] = "false"

    report = run_benchmark(args.dataset, args.output)
    s = report["summary"]
    print(f"\n=== Document Extraction Benchmark ({report['documents_count']} docs · {report['model']}) ===")
    print(
        f"  Macro P={s['macro_precision']*100:.1f}% · R={s['macro_recall']*100:.1f}% · "
        f"F1={s['macro_f1']*100:.1f}% · Schema={s['schema_validity_rate']*100:.1f}% · "
        f"Grounding={s['mean_grounding_score']*100:.1f}%"
    )
    for field, m in report["per_field"].items():
        print(f"  - {field:24s} P={m['precision']*100:5.1f}%  R={m['recall']*100:5.1f}%  F1={m['f1']*100:5.1f}%")
    print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
