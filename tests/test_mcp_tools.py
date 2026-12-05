"""End-to-end: call the tools through a real MCP client against the loaded database."""
import anyio
import pytest
from mcp import Client

from ops_mcp.db import rows
from ops_mcp.server import mcp
from tests.conftest import needs_db

pytestmark = needs_db


def call(name, args):
    async def go():
        async with Client(mcp) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


def test_tools_are_listed_as_read_only():
    async def go():
        async with Client(mcp) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in anyio.run(go)}
    assert {"get_order", "track_shipment", "find_customer_orders"} <= set(tools)
    assert all(tools[n].annotations.read_only_hint for n in ("get_order", "track_shipment", "find_customer_orders"))


def test_get_order_amounts_match_the_database():
    oid = rows("SELECT order_id FROM orders WHERE status='delivered' LIMIT 1")[0]["order_id"]
    paid = float(rows("SELECT sum(amount) s FROM payments WHERE order_id=%s", (oid,))[0]["s"])
    r = call("get_order", {"order_id": oid})
    assert not r.is_error
    assert r.structured_content["order_id"] == oid
    assert r.structured_content["amount_paid"] == pytest.approx(paid)


def test_malicious_input_is_rejected_and_audited():
    r = call("get_order", {"order_id": "1' OR '1'='1"})
    assert r.is_error and "not a valid order id" in r.content[0].text
    last = rows("SELECT tool, outcome FROM audit_log ORDER BY id DESC LIMIT 1")[0]
    assert last == {"tool": "get_order", "outcome": "error"}


def test_unknown_order():
    r = call("track_shipment", {"order_id": "f" * 32})
    assert r.is_error and "No order" in r.content[0].text


def test_customer_orders_newest_first_and_limited():
    cid = rows("SELECT customer_unique_id FROM customers GROUP BY 1 HAVING count(*) >= 3 LIMIT 1")[0]["customer_unique_id"]
    out = call("find_customer_orders", {"customer_unique_id": cid, "limit": 2}).structured_content["result"]
    assert len(out) == 2 and out[0]["purchased_at"] >= out[1]["purchased_at"]
