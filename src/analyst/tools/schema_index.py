"""Schema retrieval: pick the warehouse tables relevant to a question.

Each table gets a short document (what a row is, its key columns, its joins).
Documents are embedded once with the project's dense embedder and searched in
memory: there are only 24 tables, so no vector store is needed. Two cheap
additions on top:

* glossary terms found in the question add the tables they need (for example
  "state" adds customer_address) and their definitions go into the prompt;
* value linking: product categories and classes named in the question ("bedding",
  "televisions") add the item table plus a hint naming the exact column value,
  since class names repeat across categories.

`render` writes the chosen tables compactly for the model: every column with a
short description and, for keys, the table it joins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from analyst.retrieval.embed import Embedder
from analyst.tools.schema_docs import (
    GLOSSARY,
    RETURN_LINKS,
    TABLE_DOCS,
    column_description,
    join_target,
)
from analyst.tools.sql import SqlRunner


@dataclass
class Table:
    name: str
    prefix: str
    columns: list[tuple[str, str]]  # (name, type)
    doc: str = ""


@dataclass
class SchemaContext:
    tables: list[str]
    glossary: list[str] = field(default_factory=list)
    text: str = ""


def _prefix(columns: list[str]) -> str:
    heads = {c.split("_", 1)[0] for c in columns if "_" in c}
    return heads.pop() if len(heads) == 1 else ""


class SchemaIndex:
    def __init__(self, sql: SqlRunner, embedder: Embedder | None = None) -> None:
        self.sql = sql
        self.embedder = embedder or Embedder()
        self.tables = self._load_tables()
        self.item_values = self._load_item_values()
        self._vectors: np.ndarray | None = None

    def _load_item_values(self) -> list[tuple[str, str]]:
        """(category, class) pairs present in the warehouse."""
        res = self.sql.run(
            "SELECT DISTINCT i_category, i_class FROM item "
            "WHERE i_category IS NOT NULL AND i_class IS NOT NULL ORDER BY 1, 2",
            max_rows=10_000,
        )
        return [(c, k) for c, k in res.rows]

    def link_values(self, question: str) -> list[str]:
        """Hints for category / class values named in the question."""
        q = question.lower()

        def named(value: str) -> bool:
            v = value.lower()
            forms = {v, v.rstrip("s")} if len(v) > 4 else {v}
            return any(re.search(rf"\b{re.escape(f)}s?\b", q) for f in forms)

        hints = []
        for cat in sorted({c for c, _ in self.item_values}):
            if named(cat):
                hints.append(f"'{cat}' is a value of item.i_category.")
        for cat, cls in self.item_values:
            if named(cls):
                hints.append(f"'{cls}' is a value of item.i_class (in i_category '{cat}').")
        return hints

    def _load_tables(self) -> dict[str, Table]:
        res = self.sql.run(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            # Only the warehouse's own tables: governed connections add temp views of the
            # same names (src/analyst/governance), which must not be listed twice.
            "WHERE table_schema = 'main' AND table_catalog = current_database() "
            "ORDER BY table_name, ordinal_position",
            max_rows=100_000,
        )
        if not res.ok or res.truncated:
            raise RuntimeError(f"could not read the warehouse schema: {res.error or 'truncated'}")
        tables: dict[str, Table] = {}
        for name, col, typ in res.rows:
            if name not in TABLE_DOCS:  # only documented warehouse tables
                continue
            tables.setdefault(name, Table(name, "", [])).columns.append((col, typ))
        for t in tables.values():
            t.prefix = _prefix([c for c, _ in t.columns])
            joins = sorted({j.split(".")[0] for c, _ in t.columns
                            if (j := join_target(t.prefix, c)) and not j.startswith(t.name + ".")})
            key_cols = ", ".join(c for c, _ in t.columns[:12])
            t.doc = (
                f"{t.name}: {TABLE_DOCS[t.name]} Joins: {', '.join(joins) or 'none'}. "
                f"Columns include {key_cols}."
            )
        missing = set(TABLE_DOCS) - set(tables)
        if missing:
            raise RuntimeError(f"documented tables missing from the warehouse: {sorted(missing)}")
        return tables

    def _matrix(self) -> np.ndarray:
        if self._vectors is None:
            self._vectors = self.embedder.dense_passages([t.doc for t in self.tables.values()])
        return self._vectors

    @property
    def prefixes(self) -> dict[str, str]:
        """Table -> column prefix, e.g. item -> i (for the join checks)."""
        return {name: t.prefix for name, t in self.tables.items()}

    def retrieve(self, question: str, k: int = 3) -> SchemaContext:
        names = list(self.tables)
        scores = self._matrix() @ self.embedder.dense_query(question)
        chosen = [names[i] for i in np.argsort(-scores)[:k]]
        q = question.lower()
        glossary = []
        for keywords, definition, needs in GLOSSARY:
            if any(re.search(rf"\b{re.escape(w)}", q) for w in keywords):
                glossary.append(definition)
                chosen += [t for t in needs if t not in chosen]
        values = self.link_values(question)
        if values and "item" not in chosen:
            chosen.append("item")
        glossary += values
        ctx = SchemaContext(tables=chosen, glossary=glossary)
        ctx.text = self.render(ctx)
        return ctx

    def render(self, ctx: SchemaContext) -> str:
        parts = []
        for name in ctx.tables:
            t = self.tables[name]
            lines = [f"TABLE {name}  -- {TABLE_DOCS[name]}"]
            for col, _typ in t.columns:
                target = join_target(t.prefix, col)
                desc = column_description(t.prefix, col)
                if target and target.startswith(name + "."):
                    desc = "primary key"
                lines.append(f"  {col}: {desc}")
            if name in RETURN_LINKS:
                # Said this way because the 7B joined returns to sales when it did not
                # need to, on one key only (docs/challenges.md, C11).
                lines.append("  -- has its own item, customer and date keys; join the "
                             "sales table only for a column this table lacks, and then on "
                             f"both keys: {RETURN_LINKS[name]}")
            parts.append("\n".join(lines))
        if ctx.glossary:
            parts.append("DEFINITIONS\n" + "\n".join(f"- {g}" for g in ctx.glossary))
        return "\n\n".join(parts)
