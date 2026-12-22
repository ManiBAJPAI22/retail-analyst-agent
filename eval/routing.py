"""Routing between the fine-tuned 7B and the large hosted model, measured from recorded runs.

The fine-tuned 7B is cheap and good on this warehouse; the large model is
more accurate but costs per token. A cascade sends every question to the 7B
first and escalates to the large model only when the 7B's query fails (an
execution error, or no SQL in its reply). That decision uses nothing but
what is known when the 7B answers, so it can be scored offline from the runs
in eval/results/sql_models/, question by question:

* accuracy: the 7B's result if it was kept, otherwise the large model's;
* cost per 1,000 queries: the 7B's cost for every question plus the large
  model's for the escalated ones (prices as in eval/report_sql_models.py);
* escalation rate.

Shown beside each model alone and an oracle (always the model that was
right), which bounds what any router could reach.

    uv run python -m eval.routing
"""

from __future__ import annotations

from typing import Any

from eval.report_sql_models import GROQ_PRICE, H100_PER_SECOND, latest

SMALL = "finetuned-qwen2.5-coder-7b-lora-vllm"
LARGE = "gpt-oss-120b-groq"


def per_query_cost(run: dict[str, Any], row: dict[str, Any]) -> float:
    meta = run["meta"]
    if "groq.com" in meta["base_url"]:
        p_in, p_out = GROQ_PRICE[meta["model"]]
        return (row["input_tokens"] * p_in + row["output_tokens"] * p_out) / 1e6
    tput = latest(f"{meta['label']}-c16", meta["suite"])
    if tput and "seconds_per_query" in tput["summary"]:  # measured with 16 in flight
        return float(tput["summary"]["seconds_per_query"]) * H100_PER_SECOND
    return float(row["latency_s"]) * H100_PER_SECOND  # sequential upper bound


def route(suite: str) -> dict[str, Any] | None:
    small, large = latest(SMALL, suite), latest(LARGE, suite)
    if not small or not large:
        return None
    s_rows = {r["id"]: r for r in small["rows"]}
    l_rows = {r["id"]: r for r in large["rows"]}
    ids = sorted(set(s_rows) & set(l_rows))
    if len(ids) < len(s_rows):
        return None  # the large model's run is incomplete

    def summary(correct: list[bool], cost: list[float], escalated: int = 0) -> dict[str, Any]:
        return {"accuracy": round(sum(correct) / len(ids), 4),
                "cost_per_1000": round(1000 * sum(cost) / len(ids), 3),
                "escalated": round(escalated / len(ids), 4)}

    s_cost = [per_query_cost(small, s_rows[i]) for i in ids]
    l_cost = [per_query_cost(large, l_rows[i]) for i in ids]
    escalate = [s_rows[i]["error"] is not None for i in ids]
    cascade_ok = [l_rows[i]["correct"] if e else s_rows[i]["correct"]
                  for i, e in zip(ids, escalate, strict=True)]
    cascade_cost = [sc + (lc if e else 0.0)
                    for sc, lc, e in zip(s_cost, l_cost, escalate, strict=True)]
    oracle_ok = [s_rows[i]["correct"] or l_rows[i]["correct"] for i in ids]
    return {
        "questions": len(ids),
        "fine-tuned 7B alone": summary([s_rows[i]["correct"] for i in ids], s_cost),
        "large model alone": summary([l_rows[i]["correct"] for i in ids], l_cost, len(ids)),
        "cascade (escalate on failure)": summary(cascade_ok, cascade_cost, sum(escalate)),
        "oracle (upper bound)": summary(oracle_ok, [0.0] * len(ids)),
    }


def table() -> str:
    lines = ["| Router | TPC-DS accuracy | TPC-DS cost / 1,000 | BIRD accuracy | BIRD cost / 1,000 "
             "| Escalated (TPC-DS / BIRD) |", "|---|---|---|---|---|---|"]
    t, b = route("tpcds"), route("bird")
    names = ["fine-tuned 7B alone", "large model alone", "cascade (escalate on failure)",
             "oracle (upper bound)"]
    for name in names:
        cells = []
        for r in (t, b):
            if r is None:
                cells += ["pending", ""]
            else:
                cost = "" if name.startswith("oracle") else f"${r[name]['cost_per_1000']:.2f}"
                cells += [f"{100 * r[name]['accuracy']:.1f}%", cost]
        esc = " / ".join("" if r is None else f"{100 * r[name]['escalated']:.0f}%" for r in (t, b))
        lines.append(f"| {name} | {' | '.join(cells)} | {esc} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
