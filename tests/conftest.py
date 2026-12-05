import os

import psycopg
import pytest


def _db_ready() -> bool:
    try:
        with psycopg.connect(os.environ.get("STORE_DSN", ""), connect_timeout=3) as c:
            return c.execute("SELECT count(*) FROM orders").fetchone()[0] > 0
    except Exception:
        return False


DB_READY = _db_ready()
needs_db = pytest.mark.skipif(not DB_READY, reason="store database not loaded (set STORE_DSN)")
