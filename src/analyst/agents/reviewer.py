"""Reviewer: check an answer against its evidence before it is returned.

The checks are code, not a model judging a model, so they are exact and cheap:

1. Citations: every cited review ID must be among the reviews retrieved for this
   question (catches copied example IDs, finding F3, and miscopied IDs, F4).
2. Numbers: every number stated in the answer must appear in the query result or
   in a retrieved review, allowing the rounding the answer used. Years and small
   integers (list positions, "top 3") are exempt.
3. Result labels: when the query result is small (10 rows or fewer), each text
   value in it must be named in the answer. This catches an answer naming a
   different state or class than the data did, or leaving the key one out.

A failing answer goes back to the answer writer once with the problems listed.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

CITATION = re.compile(r"\b(?:ELEC|HOME)-[0-9a-f]{12}\b")
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
_NUMBER = re.compile(r"(?<![\w-])-?\$?\d[\d,]*(?:\.\d+)?(?![\w-])")
# Evidence may glue units to numbers ("die within 15min"); read those leniently.
_EVIDENCE_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
SMALL_INT = 12
MAX_LABEL_ROWS = 10


@dataclass
class Review:
    issues: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    denials: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def prose(answer: str) -> str:
    return _CODE.sub(" ", answer)


def _numbers(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals written) for each number in the text."""
    out = []
    for token in _NUMBER.findall(text):
        raw = token.replace("$", "").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        out.append((token, value, len(raw.split(".")[1]) if "." in raw else 0))
    return out


def _evidence_numbers(text: str) -> list[float]:
    out = []
    for token in _EVIDENCE_NUMBER.findall(text):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            continue
    return out


def _is_exempt(value: float, decimals: int, question: str) -> bool:
    if decimals == 0 and abs(value) <= SMALL_INT:
        return True  # list positions, "top 3", quarter or month numbers
    if decimals == 0 and 1990 <= value <= 2030:
        return True  # years
    return any(abs(v - value) < 1e-9 for _, v, _ in _numbers(question))


def _supported(value: float, decimals: int, evidence: list[float]) -> bool:
    for e in evidence:
        if abs(e - value) <= max(0.01, 1e-6 * abs(e)) or round(e, decimals) == value:
            return True
        if value >= 0 and e < 0 and round(-e, decimals) == value:
            return True  # "decreased by 1.69%" for a result of -1.69
    return False


def _cell_numbers(rows: list[list[Any]]) -> list[float]:
    out: list[float] = []
    for row in rows:
        for v in row:
            if isinstance(v, bool):
                continue
            if isinstance(v, int | float | Decimal):
                out.append(float(v))
            elif isinstance(v, str):
                out.extend(n for _, n, _ in _numbers(v))
    return out


def _label_named(label: str, text: str) -> bool:
    pattern = r"(?<![A-Za-z0-9])" + re.escape(label.strip()) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, re.I) is not None


def review_answer(
    answer: str,
    question: str,
    result_rows: list[list[Any]] | None,
    retrieved: dict[str, str],
    result_columns: list[str] | None = None,
) -> Review:
    """Check `answer` against the query result rows and the retrieved reviews.

    `retrieved` maps review ID to review text.
    """
    r = Review()
    text = prose(answer)

    for cid in dict.fromkeys(CITATION.findall(text)):
        if cid not in retrieved:
            r.invalid_citations.append(cid)
            r.issues.append(f"cites {cid}, which is not one of the reviews provided")

    evidence = _cell_numbers(result_rows or [])
    for review_text in retrieved.values():
        evidence.extend(_evidence_numbers(review_text))
    for token, value, decimals in _numbers(text):
        if _is_exempt(value, decimals, question) or _supported(value, decimals, evidence):
            continue
        r.unsupported_numbers.append(token)
        r.issues.append(f"states {token}, which is not in the query result or the reviews")

    if (denial := denies_data(text, result_rows)) is not None:
        r.denials.append(denial)
        r.issues.append(f'says "{denial}", but the query returned data')

    if result_rows and len(result_rows) <= MAX_LABEL_ROWS:
        for row in result_rows:
            for v in row:
                if isinstance(v, str) and v.strip() and not _label_named(v, text):
                    r.missing_labels.append(v)
                    r.issues.append(f"does not name '{v}' from the query result")
            for c, v in zip(result_columns or [], row, strict=False):
                if _period_named(c, v, text) is False:
                    kind = "quarter" if _QUARTER_COL.search(c) else "month"
                    r.missing_labels.append(f"{kind} {v}")
                    r.issues.append(f"does not state {kind} {v} from the query result")
    return r


# A sentence claiming there was nothing: "had no store return records", "there were
# none", "zero returns". Sentences about reviews are left alone: "there is no review
# evidence" is a legitimate answer to a combined question.
_DENIAL = re.compile(
    r"\b(?:(?:had|has|have|were|was|is|are|recorded)\s+no\b[^.]*"
    r"|no\s+(?:\w+\s+){0,3}(?:records?|returns?|sales|data|results?|rows?|orders?|items?)\b"
    r"|\bnone\b|\bzero\b)",
    re.I,
)
_ABOUT_REVIEWS = re.compile(r"review|customer|complain|praise|feedback|evidence|quote", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Stricter, for what the from-result fallback keeps: only sentences that report reviews.
# ("customers with a 2-year degree brought in the most revenue" is a data claim.)
_REPORTS_REVIEWS = re.compile(r"\breview|complain|prais|feedback|\[(?:ELEC|HOME)-", re.I)


def _has_data(rows: list[list[Any]] | None) -> bool:
    """The result holds something: a text label or a non-zero number."""
    for row in rows or []:
        for v in row:
            if isinstance(v, str) and v.strip():
                return True
            if isinstance(v, int | float | Decimal) and not isinstance(v, bool) and v != 0:
                return True
    return False


def denies_data(text: str, result_rows: list[list[Any]] | None) -> str | None:
    """The first sentence that says there was no data although the query returned some."""
    if not _has_data(result_rows):
        return None
    for sentence in _SENTENCE.split(text):
        if _ABOUT_REVIEWS.search(sentence):
            continue
        if m := _DENIAL.search(sentence):
            return " ".join(m.group(0).split())[:80]
    return None


_TOP_CUT = re.compile(r"\b(?:ORDER\s+BY|LIMIT)\b", re.I)


def without_order_and_limit(sql: str) -> str:
    """The query minus its final ORDER BY / LIMIT, for the answer writer: the filters say
    what the rows are, while "LIMIT 1" got read as "the first quarter" (finding F11)."""
    depth, quote = 0, ""
    for i, ch in enumerate(sql):
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and (m := _TOP_CUT.match(sql, i)) and (i == 0 or not sql[i - 1].isalnum()):
            return sql[: m.start()].rstrip().rstrip(";")
    return sql.strip().rstrip(";")


_QUARTER_COL = re.compile(r"(?:^|_)(?:quarter|qoy)$", re.I)
_MONTH_COL = re.compile(r"(?:^|_)(?:month|moy)$", re.I)
_ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def _period_named(column: str, value: Any, text: str) -> bool | None:
    """Whether a quarter or month value is stated; None if the column is neither."""
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        return None
    v = int(value)
    if _QUARTER_COL.search(column) and 1 <= v <= 4:
        forms = [rf"\bQ{v}\b", rf"\bquarter {v}\b", rf"\b{_ORDINAL[v]} quarter\b",
                 rf"\b{v}(?:st|nd|rd|th) quarter\b"]
    elif _MONTH_COL.search(column) and 1 <= v <= 12:
        forms = [rf"\b{calendar.month_name[v]}\b", rf"\b{calendar.month_abbr[v]}\b",
                 rf"\bmonth {v}\b"]
    else:
        return None
    return any(re.search(f, text, re.I) for f in forms)


def _column_word(column: str) -> str:
    """How a column is named in a sentence: d_qoy -> quarter, d_moy -> month."""
    if _QUARTER_COL.search(column):
        return "quarter"
    if _MONTH_COL.search(column):
        return "month"
    return column


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float | Decimal):
        f = float(v)
        return f"{f:,.0f}" if f.is_integer() else f"{f:,.2f}"
    return str(v)


def result_summary(columns: list[str], rows: list[list[Any]] | None,
                   max_rows: int = MAX_LABEL_ROWS) -> str | None:
    """A small query result in words ("musical, returns 58"), or None if too big to list."""
    if not rows or len(rows) > max_rows:
        return None
    parts = []
    for row in rows:
        cells = [v.strip() if isinstance(v, str) else f"{_column_word(c)} {_fmt(v)}"
                 for c, v in zip(columns, row, strict=False)]
        parts.append(", ".join(cells))
    return "; ".join(parts)


def review_sentences(text: str) -> list[str]:
    """The sentences of an answer that are about customer reviews."""
    return [s for s in _SENTENCE.split(" ".join(prose(text).split()))
            if _REPORTS_REVIEWS.search(s) and not s.startswith("Note:")]


def strip_invalid_citations(answer: str, invalid: list[str]) -> str:
    for cid in invalid:
        answer = re.sub(rf"\s*\[{re.escape(cid)}\]", "", answer)
        answer = answer.replace(cid, "")
    return answer


# Opaque identifiers (item IDs such as AAAAAAAAFLDAAAAA): long, no spaces, and
# easy for a small model to retype with one character dropped or doubled.
_OPAQUE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{10,}(?![A-Za-z0-9])")


def _one_edit_apart(a: str, b: str) -> bool:
    """True when b is a with exactly one character inserted, dropped or changed."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = next((k for k in range(len(short)) if short[k] != long_[k]), len(short))
    return short[i:] == long_[i + 1 :]


def repair_copied_labels(answer: str, rows: list[list[Any]] | None) -> tuple[str, list[str]]:
    """Fix opaque result values the model retyped one character off (finding F6).

    A token is replaced only when it is not itself a result value and exactly
    one result value is a single edit away; anything less certain is left for
    the reviewer to flag. Returns the answer and the "wrong -> right" repairs.
    """
    labels = {v for row in rows or [] for v in row
              if isinstance(v, str) and _OPAQUE.fullmatch(v.strip())}
    if not labels:
        return answer, []
    repairs = []
    lowered = {lab.lower() for lab in labels}
    for token in dict.fromkeys(_OPAQUE.findall(prose(answer))):
        if token.lower() in lowered:  # exact, or differs only in case (sentence start)
            continue
        near = [lab for lab in labels if _one_edit_apart(token, lab)]
        if len(near) == 1:
            answer = re.sub(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])",
                            near[0], answer)
            repairs.append(f"{token} -> {near[0]}")
    return answer, repairs
