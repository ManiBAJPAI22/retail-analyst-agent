"""Scoring rules for one question. Pure functions, so each rule is unit-tested.

* **SQL execution accuracy:** the agent's last successful query must return the
  gold result. Column names and column order may differ: every gold column must
  match some agent column value for value (numbers within 0.01 or float noise), with
  the same number of rows. Extra agent columns are allowed. For questions whose
  order matters (rankings, year-by-year), rows must also be in the gold order.
* **Answer accuracy:** every gold answer value must appear in the prose of the
  final answer (code blocks and inline code are ignored), as a whole word or
  number (numbers may be formatted with commas, a currency sign, or rounded to
  the precision written). Quarters and months must be stated in words or as
  "Q1"-style labels. A negative value may be stated unsigned with a decrease
  word ("decreased by 1.69%"). Known limitation: direction is not checked for
  positive values, so "decreased by 1.69%" also matches a gold +1.69.
* **Retrieval:** precision@k (share of the top k retrieved reviews that are in
  the gold set) and recall@k (share of the gold set found in the top k).
* **Citations:** cited IDs must be among the retrieved ones (none invented).
* **Latency:** model time plus tool time per question. It excludes rate-limit
  waits and is unchanged when responses are replayed from the cache.
"""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Any

REL_TOL = 1e-6  # floating-point noise in sums only; counts must match exactly
ABS_TOL = 0.01


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float | Decimal):  # DuckDB returns sums of decimals as Decimal
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.replace(",", "").strip())
        except ValueError:
            return None
    return None


def values_equal(a: Any, b: Any) -> bool:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= max(ABS_TOL, REL_TOL * abs(nb))
    return str(a).strip().lower() == str(b).strip().lower()


def _column_matches(gold: list[Any], agent: list[Any], ordered: bool) -> bool:
    if len(gold) != len(agent):
        return False
    if ordered:
        return all(values_equal(g, a) for g, a in zip(gold, agent, strict=True))
    remaining = list(agent)
    for g in gold:
        for i, a in enumerate(remaining):
            if values_equal(g, a):
                del remaining[i]
                break
        else:
            return False
    return True


def result_matches(
    gold_cols: list[str],
    gold_rows: list[list[Any]],
    agent_rows: list[list[Any]],
    ordered: bool,
) -> bool:
    """True if every gold column is reproduced by some agent column."""
    if not agent_rows or len(agent_rows) != len(gold_rows):
        return False
    agent_cols = list(zip(*agent_rows, strict=True))
    used: set[int] = set()
    for j in range(len(gold_cols)):
        gold_col = [row[j] for row in gold_rows]
        hit = next(
            (
                i
                for i, col in enumerate(agent_cols)
                if i not in used and _column_matches(gold_col, list(col), ordered)
            ),
            None,
        )
        if hit is None:
            return False
        used.add(hit)
    if not ordered:
        # Columns matched independently; also require the gold rows to exist as rows.
        return _rows_match_unordered(gold_rows, agent_rows)
    return True


def _rows_match_unordered(gold_rows: list[list[Any]], agent_rows: list[list[Any]]) -> bool:
    remaining = list(agent_rows)
    for g in gold_rows:
        for i, a in enumerate(remaining):
            if all(any(values_equal(gv, av) for av in a) for gv in g):
                del remaining[i]
                break
        else:
            return False
    return True


_NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def _numbers_in(text: str) -> list[tuple[float, int]]:
    """Numbers in the text, each with the number of decimals it was written with."""
    out = []
    for token in _NUMBER.findall(text):
        raw = token.replace("$", "").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        out.append((value, len(raw.split(".")[1]) if "." in raw else 0))
    return out


_DECREASE = re.compile(
    r"\b(decreas\w*|declin\w*|fell|fall\w*|dropp?\w*|down|lower|shrank|reduc\w*|"
    r"loss|lost|negative|deficit)\b", re.I
)


def value_in_answer(value: Any, answer: str) -> bool:
    n = _num(value)
    if n is not None and not isinstance(value, str):
        # A negative change may be stated as "decreased by 1.69%": the sign is in words.
        targets = [n, -n] if n < 0 and _DECREASE.search(answer) else [n]
        for x, decimals in _numbers_in(answer):
            for t in targets:
                # Exact within tolerance, or the gold value rounded to the precision written.
                if abs(x - t) <= max(ABS_TOL, REL_TOL * abs(t)) or round(t, decimals) == x:
                    return True
        return False
    pattern = r"(?<![A-Za-z0-9])" + re.escape(str(value).strip()) + r"(?![A-Za-z0-9])"
    return re.search(pattern, answer, re.I) is not None


_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def prose_of(answer: str) -> str:
    """The answer without code blocks or inline code: SQL shown is not a stated answer."""
    return _CODE.sub(" ", answer)


def answer_correct(
    values: list[Any], answer: str, aliases: list[list[str]] | None = None
) -> bool:
    """Every gold value is stated in the prose (or one of its accepted wordings is)."""
    if not values:
        return False
    prose = prose_of(answer)
    for i, v in enumerate(values):
        accepted = aliases[i] if aliases else None
        if accepted:
            if not any(value_in_answer(a, prose) for a in accepted):
                return False
        elif not value_in_answer(v, prose):
            return False
    return True


def precision_recall_at_k(
    retrieved: list[str], gold: set[str], k: int = 10
) -> tuple[float | None, float | None]:
    if not gold:
        return None, None
    top = retrieved[:k]
    hits = sum(1 for r in top if r in gold)
    precision = hits / len(top) if top else 0.0
    return precision, hits / len(gold)


def citations_valid(cited: list[str], retrieved: list[str]) -> bool:
    return set(cited) <= set(retrieved)


def score(
    question: dict[str, Any], trace: dict[str, Any], last_ok: dict[str, Any] | None
) -> dict[str, Any]:
    """Score one traced run. `last_ok` is {"columns", "rows"} of the last successful SQL."""
    s: dict[str, Any] = {"id": question["id"], "group": question["group"]}
    if gold := question.get("gold_result"):
        s["sql_correct"] = bool(last_ok) and result_matches(
            gold["columns"], gold["rows"], last_ok["rows"] if last_ok else [], question["ordered"]
        )
        s["used_sql"] = last_ok is not None
        s["answer_correct"] = answer_correct(
            question["answer_values"], trace["answer"], question.get("answer_aliases")
        )
    if "gold_review_ids" in question:
        gold_ids = set(question["gold_review_ids"])
        p, r = precision_recall_at_k(trace["retrieved_ids"], gold_ids)
        s["precision_at_10"], s["recall_at_10"] = p, r
        s["searched"] = bool(trace["retrieved_ids"])
        s["cited_any"] = bool(trace["cited_ids"])
        s["citations_valid"] = citations_valid(trace["cited_ids"], trace["retrieved_ids"])
        cited_relevant = [c for c in trace["cited_ids"] if c in gold_ids]
        s["cited_relevant"] = len(cited_relevant)
    notes = trace.get("notes") or {}
    if "review_initial_ok" in notes:
        s["reviewer_flagged"] = not notes["review_initial_ok"]
        s["reviewer_final_ok"] = notes["review_final_ok"]
    s["stop_reason"] = trace["stop_reason"]
    s["llm_calls"] = trace["llm_calls"]
    s["recovered_calls"] = trace["recovered_calls"]
    s["input_tokens"] = trace["input_tokens"]
    s["output_tokens"] = trace["output_tokens"]
    s["llm_seconds"] = trace["llm_seconds"]
    s["latency_seconds"] = trace["latency_seconds"]
    s["wall_seconds"] = trace["wall_seconds"]
    return s


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per group and overall. Rates are over questions where the metric applies."""

    def rate(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def pct(values: list[float], q: float) -> float | None:
        if not values:
            return None
        s = sorted(values)
        return round(s[min(len(s) - 1, int(q * len(s)))], 2)

    out: dict[str, Any] = {}
    groups = Counter(r["group"] for r in scores)
    for name in [*sorted(groups), "all"]:
        rows = scores if name == "all" else [r for r in scores if r["group"] == name]
        latency = [r["latency_seconds"] for r in rows]
        out[name] = {
            "questions": len(rows),
            "sql_exec_accuracy": rate(rows, "sql_correct"),
            "answer_accuracy": rate(rows, "answer_correct"),
            "used_sql_rate": rate(rows, "used_sql"),
            "precision_at_10": rate(rows, "precision_at_10"),
            "recall_at_10": rate(rows, "recall_at_10"),
            "cited_any_rate": rate(rows, "cited_any"),
            "citations_valid_rate": rate(rows, "citations_valid"),
            "completed_rate": round(sum(r["stop_reason"] == "answer" for r in rows) / len(rows), 4),
            "llm_calls": sum(r["llm_calls"] for r in rows),
            "recovered_calls": sum(r["recovered_calls"] for r in rows),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "p50_seconds": pct(latency, 0.5),
            "p95_seconds": pct(latency, 0.95),
            "reviewer_flag_rate": rate(rows, "reviewer_flagged"),
            "reviewer_final_ok_rate": rate(rows, "reviewer_final_ok"),
        }
    return out
