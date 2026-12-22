"""BIRD text-to-SQL data: the prompt format, shared by training and evaluation.

BIRD (bird-bench.github.io, CC BY-SA 4.0) questions run on SQLite databases
the model has never seen. The prompt mirrors the SQL analyst's TPC-DS prompt
(the same `TABLE name / column: description` layout, one query in a ```sql
block), with SQLite instead of DuckDB and BIRD's per-question hint
("evidence") added to the question. Schemas come from BIRD's tables files
(names, types, primary and foreign keys), so building a prompt needs no
database.

Training pairs come from BIRD train, read from the official archive with
HTTP range requests: the questions and schemas are 5 MB inside a 9 GB file
that is mostly databases.

    uv run python -m training.bird
"""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import httpx
import typer

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "raw" / "bird"
TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"

BIRD_SYSTEM = """\
You write SQLite SQL for the database below. Use only the tables and columns
listed; join through the keys shown. Answer with exactly one read-only query
in a ```sql code block and nothing else.

{schema}
"""

_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

app = typer.Typer(add_completion=False, help=__doc__)


def quote(name: str) -> str:
    """SQLite identifier as it must be written in a query."""
    return name if _PLAIN.match(name) else f"`{name}`"


DESC_CHARS = 150  # per column; keeps prompts inside a 4,096-token local context
SAMPLE_CHARS = 30


def load_descriptions(db_dir: Path) -> dict[tuple[str, str], str]:
    """(table, column) -> BIRD's description of the column, shortened."""
    out: dict[tuple[str, str], str] = {}
    for f in sorted((db_dir / "database_description").glob("*.csv")):
        text = f.read_bytes().decode("utf-8-sig", errors="replace")
        for row in csv.DictReader(io.StringIO(text)):
            col = (row.get("original_column_name") or "").strip()
            if not col:
                continue
            name = (row.get("column_name") or "").strip()
            parts = [name if name and name.lower() != col.lower() else "",
                     (row.get("column_description") or "").strip(),
                     (row.get("value_description") or "").strip()]
            desc = " ".join(" ".join(p for p in parts if p).split())
            if desc and desc.lower() != col.lower():
                out[(f.stem.lower(), col.lower())] = desc[:DESC_CHARS]
    return out


def sample_values(sqlite_path: Path, table: str, column: str, k: int = 3) -> list[str]:
    """A few distinct short values of a text column, to show its spelling and format."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        rows = con.execute(f"SELECT DISTINCT {quote(column)} FROM {quote(table)} "
                           f"WHERE {quote(column)} IS NOT NULL LIMIT 20").fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()
    vals = [str(r[0]) for r in rows if isinstance(r[0], str) and 0 < len(r[0]) <= SAMPLE_CHARS]
    return vals[:k]


def render_schema(t: dict[str, Any], descriptions: dict[tuple[str, str], str] | None = None,
                  sqlite_path: Path | None = None) -> str:
    """One BIRD tables-file entry in the analyst's schema layout.

    With `descriptions` (and `sqlite_path`), each column also gets BIRD's
    description and, for text columns, a few example values.
    """
    tables = t["table_names_original"]
    cols = t["column_names_original"]  # [table index, name]; index 0 is "*"
    types = t["column_types"]
    pks: set[int] = set()
    for pk in t["primary_keys"]:
        pks.update(pk if isinstance(pk, list) else [pk])
    fks = {a: b for a, b in t["foreign_keys"]}
    parts = []
    for ti, table in enumerate(tables):
        lines = [f"TABLE {quote(table)}"]
        for ci, (tix, name) in enumerate(cols):
            if tix != ti:
                continue
            desc = [types[ci]]
            if ci in pks:
                desc.append("primary key")
            if ci in fks:
                ttab, tcol = cols[fks[ci]]
                desc.append(f"joins {quote(tables[ttab])}.{quote(tcol)}")
            if descriptions is not None:
                if about := descriptions.get((table.lower(), name.lower())):
                    desc.append(about)
                if sqlite_path is not None and types[ci] == "text" and \
                        (vals := sample_values(sqlite_path, table, name)):
                    desc.append("e.g. " + ", ".join(repr(v) for v in vals))
            lines.append(f"  {quote(name)}: {', '.join(desc)}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def user_message(question: str, evidence: str | None) -> str:
    return f"{question}\nHint: {evidence}" if evidence and evidence.strip() else question


def messages(schema: str, question: str, evidence: str | None) -> list[dict[str, str]]:
    return [{"role": "system", "content": BIRD_SYSTEM.format(schema=schema)},
            {"role": "user", "content": user_message(question, evidence)}]


class _Range(io.RawIOBase):
    """Seekable read-only view of a remote file, over HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        self.http = httpx.Client(timeout=120, follow_redirects=True)
        self.size = int(self.http.head(url).headers["content-length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b: Any) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        r = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        r.raise_for_status()
        b[: len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def fetch_train(dest: Path = RAW / "train") -> Path:
    """train.json and train_tables.json from the official archive (cached)."""
    dest.mkdir(parents=True, exist_ok=True)
    wanted = ["train/train.json", "train/train_tables.json"]
    if all((dest / Path(w).name).exists() for w in wanted):
        return dest
    with zipfile.ZipFile(io.BufferedReader(_Range(TRAIN_URL), buffer_size=1 << 20)) as z:
        for w in wanted:
            (dest / Path(w).name).write_bytes(z.read(w))
    return dest


@app.command()
def main(max_chars: int = typer.Option(12_000, help="Drop prompts longer than this.")) -> None:
    src = fetch_train()
    train = json.loads((src / "train.json").read_text())
    tables = {t["db_id"]: t for t in json.loads((src / "train_tables.json").read_text())}
    schemas = {db: render_schema(t) for db, t in tables.items()}
    out, dropped = [], {"no_schema": 0, "too_long": 0}
    for i, ex in enumerate(train):
        db = ex["db_id"]
        if db not in schemas:
            dropped["no_schema"] += 1
            continue
        msgs = messages(schemas[db], ex["question"], ex.get("evidence"))
        if sum(len(m["content"]) for m in msgs) > max_chars:
            dropped["too_long"] += 1
            continue
        out.append({"id": f"bird-train-{i}", "source": "bird", "db_id": db, "split": "train",
                    "question": ex["question"], "sql": ex["SQL"],
                    "messages": [*msgs, {"role": "assistant",
                                         "content": f"```sql\n{ex['SQL']}\n```"}]})
    dest = HERE / "data" / "bird_sft.jsonl"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    stats = {"source": TRAIN_URL, "examples": len(train), "kept": len(out), "dropped": dropped,
             "databases": len({r["db_id"] for r in out})}
    (HERE / "data" / "bird_sft_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    app()
