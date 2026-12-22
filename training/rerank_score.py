"""Score rerankers on fixed candidate lists: precision@10 before and after reranking.

Light on purpose (only sentence-transformers), so it runs on a GPU machine
without the warehouse or the review index: the candidates (each evaluation
question's top 50 from hybrid search, with the review text and the gold
relevant IDs) are exported where the index lives (eval/rerank_eval.py).
"""

from __future__ import annotations

import statistics
import time
from typing import Any

K = 10


def score(candidates: list[dict[str, Any]], rerankers: dict[str, str]) -> list[dict[str, Any]]:
    """rerankers: name -> model name or path. Returns one row per setting."""
    from sentence_transformers.cross_encoder import CrossEncoder

    orders: dict[str, list[tuple[str, list[str], set[str]]]] = {"hybrid search only": []}
    seconds: dict[str, list[float]] = {}
    for c in candidates:
        orders["hybrid search only"].append((c["set"], c["ids"], set(c["gold"])))
    for name, model_id in rerankers.items():
        model = CrossEncoder(model_id, max_length=256)
        orders[name] = []
        for c in candidates:
            t0 = time.perf_counter()
            scores = model.predict([(c["question"], p) for p in c["passages"]])
            seconds.setdefault(name, []).append(time.perf_counter() - t0)
            ranked = [i for _, i in sorted(zip(scores, c["ids"], strict=True),
                                           key=lambda x: -float(x[0]))]
            orders[name].append((c["set"], ranked, set(c["gold"])))
    rows = []
    for name, items in orders.items():
        by_set: dict[str, list[float]] = {}
        for set_name, ids, gold in items:
            by_set.setdefault(set_name, []).append(sum(1 for i in ids[:K] if i in gold) / K)
        every = [v for vs in by_set.values() for v in vs]
        rows.append({"setting": name, "precision_at_10": round(statistics.mean(every), 4),
                     **{f"precision_at_10_{s}": round(statistics.mean(v), 4)
                        for s, v in sorted(by_set.items())},
                     "rerank_seconds_per_question":
                         round(statistics.mean(seconds[name]), 3) if name in seconds else None})
    return rows
