"""A SQL runner that enforces a role and writes an audit log.

`GovernedSqlRunner` is a drop-in `SqlRunner`: its connection gets the role's
views when it opens (policy.apply_role), every query is checked for ways
around them first (policy.check_access), and every query, allowed or not, is
appended to the audit log with who ran it, the outcome, row count and time.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from analyst.governance.policy import Role, apply_role, check_access
from analyst.tools.sql import SqlResult, SqlRunner

DEFAULT_AUDIT = Path(__file__).resolve().parents[3] / "data" / "audit" / "audit.jsonl"


class AuditLog:
    """Append-only JSON lines; one line per query."""

    def __init__(self, path: Path = DEFAULT_AUDIT) -> None:
        self.path = path
        self._lock = threading.Lock()

    def record(self, **event: Any) -> None:
        line = json.dumps({"ts": datetime.now(tz=UTC).isoformat(), **event}, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(line + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]


class GovernedSqlRunner(SqlRunner):
    def __init__(self, role: Role, user: str = "", audit: AuditLog | None = None,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.role = role
        self.user = user
        self.audit = audit or AuditLog()
        self._database: str | None = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        fresh = self._con is None
        con = super()._connect()
        if fresh:
            self._database = con.execute("SELECT current_database()").fetchone()[0]  # type: ignore[index]
            apply_role(con, self.role)
        return con

    def run(self, sql: str, max_rows: int | None = None) -> SqlResult:
        self._connect()
        assert self._database is not None
        if refusal := check_access(sql, self._database):
            result = SqlResult(sql=sql, error=f"access denied: {refusal}")
        else:
            result = super().run(sql, max_rows)
        self.audit.record(user=self.user, role=self.role.name, sql=sql, ok=result.ok,
                          error=result.error, rows=len(result.rows), seconds=result.seconds)
        return result
