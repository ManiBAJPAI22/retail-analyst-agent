"""Read-only SQL over the DuckDB warehouse, for agents.

Guards, in layers:

* the connection is opened read-only, so the database rejects any write;
* external access is disabled, so queries cannot read local files or URLs
  (`read_csv('/etc/passwd')` would otherwise work on a read-only connection);
* only one SELECT / WITH statement per call;
* a timeout interrupts long queries, and results are capped at `max_rows`.

Errors are returned as text, not raised, so the agent can read them and retry.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from analyst.config import settings

_ALLOWED_START = re.compile(r"^\s*(select|with)\b", re.I)


@dataclass
class SqlResult:
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_text(self, max_chars: int = 6000) -> str:
        """Compact rendering for the model: header plus rows, tab-separated."""
        if self.error:
            return f"ERROR: {self.error}"
        lines = ["\t".join(self.columns)]
        lines += ["\t".join("NULL" if v is None else str(v) for v in row) for row in self.rows]
        text = "\n".join(lines)
        note = f"\n({len(self.rows)} rows{', truncated' if self.truncated else ''})"
        if len(text) > max_chars:
            text, note = text[:max_chars], f"\n(output cut at {max_chars} chars){note}"
        return text + note


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", "", sql)
    return re.sub(r"/\*.*?\*/", "", sql, flags=re.S)


def check_statement(sql: str) -> str | None:
    """Return an error message if `sql` is not a single SELECT/WITH statement."""
    body = _strip_comments(sql).strip().rstrip(";").strip()
    if not body:
        return "empty query"
    if ";" in body:
        return "only one statement per call"
    if not _ALLOWED_START.match(body):
        return "only SELECT (or WITH ... SELECT) queries are allowed"
    return None


class SqlRunner:
    def __init__(
        self, path: Path | None = None, timeout_s: float = 20.0, max_rows: int = 200
    ) -> None:
        self.path = path or settings.resolved_warehouse_path()
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self._con: duckdb.DuckDBPyConnection | None = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            config: dict[str, Any] = {"enable_external_access": False}
            if threads := os.environ.get("DUCKDB_THREADS"):
                # One thread makes row order the same on every machine where a query
                # leaves it open (the CI evaluation replays prompts that contain rows).
                config["threads"] = int(threads)
            self._con = duckdb.connect(str(self.path), read_only=True, config=config)
        return self._con

    def run(self, sql: str, max_rows: int | None = None) -> SqlResult:
        limit = max_rows or self.max_rows
        result = SqlResult(sql=sql)
        if problem := check_statement(sql):
            result.error = problem
            return result
        con = self._connect()
        timer = threading.Timer(self.timeout_s, con.interrupt)
        started = time.monotonic()
        timer.start()
        try:
            cur = con.execute(sql)
            result.columns = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(limit + 1)
            result.truncated = len(rows) > limit
            result.rows = [list(r) for r in rows[:limit]]
        except duckdb.InterruptException:
            result.error = f"query timed out after {self.timeout_s:.0f}s"
        except duckdb.Error as e:
            result.error = str(e).splitlines()[0][:500]
        finally:
            timer.cancel()
            result.seconds = round(time.monotonic() - started, 3)
        return result

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
