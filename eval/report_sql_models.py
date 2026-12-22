"""The text-to-SQL comparison table, from the latest run of each model on each suite.

Cost per 1,000 queries uses each run's measured tokens or seconds and the
published prices below (checked 2026-12-22; prices change, so each one is
stated with its source):

* Groq `openai/gpt-oss-120b`: $0.15 per million input tokens, $0.60 per
  million output tokens (console.groq.com models page and changelog; an older
  Groq page lists $0.33 / $0.71). Output tokens include the model's hidden
  reasoning, which is billed.
* vLLM on a Modal H100: $0.001192 per GPU-second (modal.com/pricing), times
  the GPU seconds per query measured with 16 queries in flight (a `-c16`
  throughput run), since vLLM batches concurrent requests. Without such a run
  the figure is the sequential upper bound, marked "≤".
* Ollama on this laptop: no API or GPU cost.

    uv run python -m eval.report_sql_models
"""

from __future__ import annotations

import json
from typing import Any

from eval.run_sql_models import OUT

GROQ_PRICE = {"openai/gpt-oss-120b": (0.15, 0.60)}  # $ per million (input, output) tokens
H100_PER_SECOND = 0.001192

ROWS = [  # (run label, row name)
    ("gpt-oss-120b-groq", "Large hosted model (gpt-oss-120b, Groq)"),
    ("base-qwen2.5-coder-7b-ollama", "Base 7B, 4-bit, laptop (Ollama)"),
    ("base-qwen2.5-coder-7b-vllm", "Base 7B, vLLM on H100"),
    ("finetuned-qwen2.5-coder-7b-lora-vllm", "Fine-tuned 7B (LoRA), vLLM on H100"),
]


def latest(label: str, suite: str) -> dict[str, Any] | None:
    runs = sorted(OUT.glob(f"*_{suite}_{label}.json"))
    return json.loads(runs[-1].read_text()) if runs else None


def cost_per_1000(run: dict[str, Any]) -> str:
    meta, rows = run["meta"], run["rows"]
    if "groq.com" in meta["base_url"]:
        p_in, p_out = GROQ_PRICE[meta["model"]]
        per_query = sum(r["input_tokens"] * p_in + r["output_tokens"] * p_out for r in rows) \
            / len(rows) / 1e6
        return f"${1000 * per_query:.2f}"
    if "modal.run" in meta["base_url"]:
        tput = latest(f"{meta['label']}-c16", meta["suite"])
        if tput and "seconds_per_query" in tput["summary"]:  # measured with 16 in flight
            return f"${1000 * tput['summary']['seconds_per_query'] * H100_PER_SECOND:.2f}"
        per_query = sum(r["latency_s"] for r in rows) / len(rows) * H100_PER_SECOND
        return f"≤ ${1000 * per_query:.2f}"  # sequential upper bound
    return "no API cost"


def pct(v: float | None) -> str:
    return "" if v is None else f"{100 * v:.1f}%"


def table() -> str:
    lines = [
        "| Model | Exec. accuracy, TPC-DS (69) | of which held-out (32) "
        "| Exec. accuracy, BIRD sample (150) | p50 / p95 latency, TPC-DS | Cost / 1,000 queries |",
        "|---|---|---|---|---|---|",
    ]
    for label, name in ROWS:
        t, b = latest(label, "tpcds"), latest(label, "bird")
        if not t and not b:
            lines.append(f"| {name} | not run | | | | |")
            continue
        ts = t["summary"] if t else None
        tpcds = f"{pct(ts['accuracy'])} ({pct(ts['accuracy_lenient'])} lenient)" if ts else ""
        held = pct(t["summary"]["by_set"].get("heldout", {}).get("accuracy")) if t else ""
        bird = pct(b["summary"]["accuracy"]) if b else ""
        ref = t or b
        assert ref is not None
        s = ref["summary"]
        lines.append(f"| {name} | {tpcds} | {held} | {bird} | {s['p50_latency_s']:.1f} s / "
                     f"{s['p95_latency_s']:.1f} s | {cost_per_1000(ref)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
