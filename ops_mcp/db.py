"""Database access and the audit log shared by every tool."""
import functools
import json
import os
import re
from datetime import date, datetime
from decimal import Decimal

import psycopg
from psycopg.rows import dict_row
from mcp.server.mcpserver.exceptions import ToolError

DSN = os.environ.get("STORE_DSN", "postgresql://ops:ops@localhost:5432/store")
ACTOR = os.environ.get("OPS_ACTOR", "support-agent")

_ID = re.compile(r"^[0-9a-f]{32}$")


def connect() -> psycopg.Connection:
    return psycopg.connect(DSN, row_factory=dict_row)


def rows(sql: str, params: tuple = ()) -> list[dict]:
    with connect() as conn:
        return conn.execute(sql, params).fetchall()


def check_id(value: str, kind: str) -> str:
    """Olist ids are 32 lowercase hex characters. Reject anything else before it reaches SQL."""
    v = (value or "").strip().lower()
    if not _ID.match(v):
        raise ToolError(f"'{value}' is not a valid {kind} (expected 32 hex characters).")
    return v


def as_of() -> datetime:
    return datetime.fromisoformat(rows("SELECT value FROM store_meta WHERE key = 'as_of'")[0]["value"])


def _jsonable(x):
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if isinstance(x, Decimal):
        return float(x)
    return str(x)


def audit(actor: str, tool: str, args: dict, outcome: str, detail: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO audit_log (actor, tool, args, outcome, detail) VALUES (%s, %s, %s, %s, %s)",
            (actor, tool, json.dumps(args, default=_jsonable), outcome, detail))


def audited(fn):
    """Record every call of a tool, including failures, in audit_log."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
        except ToolError as e:
            blocked = type(e).__name__ == "PolicyBlocked"
            audit(ACTOR, fn.__name__, kwargs, "blocked" if blocked else "error", str(e))
            raise
        audit(ACTOR, fn.__name__, kwargs, "ok")
        return result
    return wrapper
