"""Score a model against labelled receipts.

    python eval/run_eval.py --data eval/data            # uses LLM_* env vars
    python eval/run_eval.py --data eval/data --out eval/results.md

Works on any folder with images plus a labels.jsonl of the form
{"file": ..., "amount": ..., "currency": ..., "date": ..., "category": ..., "has_alcohol": ...}.
Use it to compare a hosted model with an open-weight VLM before choosing one.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from receipt_ai.extract import ExtractionError, Extractor, client_from_env  # noqa: E402
from receipt_ai.policy import decide  # noqa: E402
from receipt_ai.schema import Receipt  # noqa: E402

FIELDS = ["amount", "currency", "date", "category", "has_alcohol"]


def field_ok(field: str, got: Receipt, want: dict) -> bool:
    if field == "amount":
        return got.amount is not None and abs(got.amount - float(want["amount"])) < 0.011
    value = getattr(got, field)
    value = value.value if hasattr(value, "value") else value
    return value == want[field]


def evaluate(extractor: Extractor, data: Path) -> dict:
    labels = [json.loads(line) for line in (data / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    hits = {f: 0 for f in FIELDS}
    all_ok = policy_ok = failures = 0
    latencies: list[float] = []
    misses: list[str] = []
    for want in labels:
        start = time.perf_counter()
        try:
            got = extractor.extract((data / want["file"]).read_bytes())
        except ExtractionError as exc:
            failures += 1
            misses.append(f"{want['file']}: invalid output ({exc})")
            continue
        finally:
            latencies.append(time.perf_counter() - start)
        oks = {f: field_ok(f, got, want) for f in FIELDS}
        for f, ok in oks.items():
            hits[f] += ok
        all_ok += all(oks.values())
        truth = Receipt.model_validate(want)
        policy_ok += decide(got).outcome == decide(truth).outcome
        wrong = [f"{f}={getattr(got, f)!s} (want {want[f]})" for f, ok in oks.items() if not ok]
        if wrong:
            misses.append(f"{want['file']}: " + ", ".join(wrong))
    n = len(labels)
    return {
        "n": n,
        "valid_json": (n - failures) / n,
        "fields": {f: hits[f] / n for f in FIELDS},
        "all_fields": all_ok / n,
        "policy_agreement": policy_ok / n,
        "latency_p50": statistics.median(latencies),
        "latency_p95": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)],
        "misses": misses,
    }


def to_markdown(r: dict, label: str) -> str:
    rows = "\n".join(f"| {f} | {v:.1%} |" for f, v in r["fields"].items())
    misses = "\n".join(f"- {m}" for m in r["misses"][:20]) or "- none"
    return f"""## {label}

Receipts: {r['n']}

| Metric | Score |
|---|---|
{rows}
| all five fields correct | {r['all_fields']:.1%} |
| policy outcome matches truth | {r['policy_agreement']:.1%} |
| valid JSON | {r['valid_json']:.1%} |
| latency p50 / p95 | {r['latency_p50']:.1f}s / {r['latency_p95']:.1f}s |

First misses:
{misses}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/data")
    ap.add_argument("--out")
    args = ap.parse_args()
    result = evaluate(Extractor(client_from_env()), Path(args.data))
    label = f"{os.environ.get('LLM_PROVIDER', 'anthropic')} / {os.environ.get('LLM_MODEL')}"
    md = to_markdown(result, label)
    print(md)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    main()
