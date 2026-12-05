"""MCP server for store support.

Read tools look things up. Write tools open tickets and *request* refunds; the policy limits are checked
in code, and a refund is only paid after a person approves it outside MCP (see ops_mcp/approve.py).

Run over stdio (Claude Desktop, Cursor, or the agent):
    STORE_DSN=postgresql://ops:ops@localhost:5432/store commerce-ops-mcp
"""
import re
from datetime import datetime
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ops_mcp.db import ACTOR, as_of, audited, check_id, connect, rows
from ops_mcp.policy import OrderMoney, PolicyBlocked, Reason, refund_ceiling


class TicketStatus(str, Enum):
    open = "open"
    waiting_on_customer = "waiting_on_customer"
    resolved = "resolved"

mcp = MCPServer(
    name="commerce-ops",
    instructions=(
        "Tools for answering customer questions about orders in an online marketplace. "
        "Look up the order before answering. Never guess an order's status or dates."
    ),
)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)


# ------------------------------------------------------------------ result shapes
class Item(BaseModel):
    item_no: int
    category: str | None
    price: float
    freight: float
    seller_city: str | None


class Order(BaseModel):
    order_id: str
    status: str
    purchased_at: datetime
    approved_at: datetime | None
    handed_to_carrier: datetime | None
    delivered_at: datetime | None
    estimated_delivery: datetime | None
    customer_city: str | None
    customer_state: str | None
    items: list[Item]
    items_total: float = Field(description="Sum of item prices, without freight")
    freight_total: float
    amount_paid: float = Field(description="Total actually paid, across all payment methods")
    payment_methods: list[str]


class Shipment(BaseModel):
    order_id: str
    stage: str = Field(description="awaiting_approval | preparing | in_transit | delivered | canceled | unavailable")
    as_of: datetime
    estimated_delivery: datetime | None
    delivered_at: datetime | None
    days_late: int = Field(description="Days past the estimated delivery date (0 if on time or not yet due)")
    summary: str


class OrderSummary(BaseModel):
    order_id: str
    status: str
    purchased_at: datetime
    amount_paid: float


# ------------------------------------------------------------------ helpers
def _order_row(order_id: str) -> dict:
    found = rows("""
        SELECT o.*, c.city AS customer_city, c.state AS customer_state
        FROM orders o JOIN customers c USING (customer_id)
        WHERE o.order_id = %s""", (order_id,))
    if not found:
        raise ToolError(f"No order with id {order_id}.")
    return found[0]


def shipment_of(o: dict, now: datetime) -> Shipment:
    now = max(now, o["purchased_at"])
    est, done = o["estimated_delivery"], o["delivered_at"]

    if o["status"] in ("canceled", "unavailable"):
        stage = o["status"]
    elif done is not None:
        stage = "delivered"
    elif o["handed_to_carrier"] is not None:
        stage = "in_transit"
    elif o["approved_at"] is not None:
        stage = "preparing"
    else:
        stage = "awaiting_approval"

    if est is None or stage in ("canceled", "unavailable"):
        late = 0
    else:
        late = max(0, ((done or now).date() - est.date()).days)

    d = lambda t: t.strftime("%d %b %Y")
    summary = {
        "canceled": "The order was canceled.",
        "unavailable": "The order could not be fulfilled (product unavailable).",
        "awaiting_approval": "Payment has not been approved yet.",
        "preparing": "Payment approved; the seller has not handed the order to the carrier yet.",
        "in_transit": f"With the carrier since {d(o['handed_to_carrier'])}." if o["handed_to_carrier"] else "",
        "delivered": f"Delivered on {d(done)}." if done else "",
    }[stage]
    if est is not None and stage not in ("canceled", "unavailable"):
        if late:
            summary += f" {late} day(s) past the estimated delivery date of {d(est)}."
        elif stage != "delivered":
            summary += f" Expected by {d(est)}."
    return Shipment(order_id=o["order_id"], stage=stage, as_of=now, estimated_delivery=est,
                    delivered_at=done, days_late=late, summary=summary.strip())


# ------------------------------------------------------------------ tools
@mcp.tool(annotations=READ_ONLY)
@audited
def get_order(order_id: str) -> Order:
    """Get an order: status, key dates, items, and what the customer paid."""
    order_id = check_id(order_id, "order id")
    o = _order_row(order_id)
    items = rows("""
        SELECT i.item_no, p.category, i.price, i.freight, s.city AS seller_city
        FROM order_items i JOIN products p USING (product_id) JOIN sellers s USING (seller_id)
        WHERE i.order_id = %s ORDER BY i.item_no""", (order_id,))
    pays = rows("SELECT method, amount FROM payments WHERE order_id = %s ORDER BY seq", (order_id,))
    return Order(
        **{k: o[k] for k in ("order_id", "status", "purchased_at", "approved_at", "handed_to_carrier",
                             "delivered_at", "estimated_delivery", "customer_city", "customer_state")},
        items=[Item(**i) for i in items],
        items_total=round(sum(float(i["price"]) for i in items), 2),
        freight_total=round(sum(float(i["freight"]) for i in items), 2),
        amount_paid=round(sum(float(p["amount"]) for p in pays), 2),
        payment_methods=sorted({p["method"] for p in pays}),
    )


@mcp.tool(annotations=READ_ONLY)
@audited
def track_shipment(order_id: str) -> Shipment:
    """Where an order is now and whether it is late compared with the promised delivery date."""
    order_id = check_id(order_id, "order id")
    return shipment_of(_order_row(order_id), as_of())


@mcp.tool(annotations=READ_ONLY)
@audited
def find_customer_orders(customer_unique_id: str, limit: int = 10) -> list[OrderSummary]:
    """List a customer's orders, newest first. Use when the customer doesn't know the order id."""
    cid = check_id(customer_unique_id, "customer id")
    limit = max(1, min(int(limit), 20))
    found = rows("""
        SELECT o.order_id, o.status, o.purchased_at,
               COALESCE((SELECT sum(amount) FROM payments p WHERE p.order_id = o.order_id), 0) AS amount_paid
        FROM orders o JOIN customers c USING (customer_id)
        WHERE c.customer_unique_id = %s
        ORDER BY o.purchased_at DESC LIMIT %s""", (cid, limit))
    if not found:
        raise ToolError(f"No orders found for customer {cid}.")
    return [OrderSummary(**{**r, "amount_paid": float(r["amount_paid"])}) for r in found]


# ------------------------------------------------------------------ policy lookup
POLICY_FILE = Path(__file__).with_name("refund_policy.md")
_STOP = set("a an the is are was be to of and or for in on at it this that with can my i do does what how "
            "when if not no get".split())


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}


def policy_sections() -> list[tuple[str, str]]:
    parts = re.split(r"^## ", POLICY_FILE.read_text(), flags=re.M)[1:]
    return [(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1].strip()) for p in parts]


class PolicySection(BaseModel):
    title: str
    text: str


@mcp.tool(annotations=READ_ONLY)
@audited
def search_policy(question: str) -> list[PolicySection]:
    """Find the parts of the store's refund and support policy that answer a question. Check this
    before promising a customer anything."""
    q = _words(question)
    scored = sorted(policy_sections(), key=lambda s: -len(q & _words(s[0] + " " + s[1])))
    hits = [s for s in scored[:2] if q & _words(s[0] + " " + s[1])]
    if not hits:
        raise ToolError("No policy section matches that question.")
    return [PolicySection(title=t, text=x) for t, x in hits]


# ------------------------------------------------------------------ refunds (request only, a human decides)
class RefundRequest(BaseModel):
    refund_id: int
    order_id: str
    amount: float
    status: str = Field(description="Always 'pending': a person from the payments team decides")
    max_allowed: float
    rule: str


def _money(conn, order_id: str) -> OrderMoney:
    o = conn.execute("SELECT * FROM orders WHERE order_id = %s FOR UPDATE", (order_id,)).fetchone()
    if o is None:
        raise ToolError(f"No order with id {order_id}.")
    t = conn.execute("""
        SELECT COALESCE(sum(price), 0) items, COALESCE(sum(freight), 0) freight
        FROM order_items WHERE order_id = %s""", (order_id,)).fetchone()
    paid = conn.execute("SELECT COALESCE(sum(amount), 0) s FROM payments WHERE order_id = %s",
                        (order_id,)).fetchone()["s"]
    r = conn.execute("""
        SELECT COALESCE(sum(amount) FILTER (WHERE status IN ('pending','approved')), 0) used,
               bool_or(status = 'pending') pending
        FROM refunds WHERE order_id = %s""", (order_id,)).fetchone()
    ship = shipment_of(o, as_of())
    return OrderMoney(status=o["status"], stage=ship.stage, days_late=ship.days_late,
                      delivered_at=o["delivered_at"], items_total=float(t["items"]),
                      freight_total=float(t["freight"]), amount_paid=float(paid),
                      already_refunded=float(r["used"]), has_pending=bool(r["pending"]))


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                                      open_world_hint=False))
@audited
def request_refund(order_id: str, amount: float, reason: Reason, note: str) -> RefundRequest:
    """Ask the payments team to refund a customer. The refund is NOT paid by this call: it stays pending
    until a person approves it. The amount must be within the policy limit for the reason given;
    requests over the limit are refused, not reduced."""
    order_id = check_id(order_id, "order id")
    if not note or len(note.strip()) < 10:
        raise ToolError("Add a short note (10+ characters) explaining the request for the payments team.")
    with connect() as conn:  # one transaction: check and insert together, order row locked
        m = _money(conn, order_id)
        cap, rule = refund_ceiling(m, reason, as_of())
        amount = round(float(amount), 2)
        if amount <= 0:
            raise PolicyBlocked("The refund amount must be positive.")
        if amount > cap:
            raise PolicyBlocked(f"R$ {amount:.2f} is more than the policy allows (R$ {cap:.2f}). {rule}")
        rid = conn.execute("""
            INSERT INTO refunds (order_id, amount, reason, requested_by)
            VALUES (%s, %s, %s, %s) RETURNING refund_id""",
            (order_id, amount, f"{reason.value}: {note.strip()}", ACTOR)).fetchone()["refund_id"]
    return RefundRequest(refund_id=rid, order_id=order_id, amount=amount, status="pending",
                         max_allowed=cap, rule=rule)


class RefundStatus(BaseModel):
    refund_id: int
    order_id: str
    amount: float
    status: str
    requested_at: datetime
    decided_at: datetime | None


@mcp.tool(annotations=READ_ONLY)
@audited
def get_refunds(order_id: str) -> list[RefundStatus]:
    """All refund requests for an order and whether each is pending, approved or rejected."""
    order_id = check_id(order_id, "order id")
    return [RefundStatus(**{**r, "amount": float(r["amount"])}) for r in rows(
        "SELECT refund_id, order_id, amount, status, requested_at, decided_at FROM refunds "
        "WHERE order_id = %s ORDER BY refund_id", (order_id,))]


# ------------------------------------------------------------------ tickets
class Ticket(BaseModel):
    ticket_id: int
    order_id: str | None
    subject: str
    status: str
    notes: list[str]


def _ticket(ticket_id: int) -> Ticket:
    t = rows("SELECT * FROM tickets WHERE ticket_id = %s", (ticket_id,))
    if not t:
        raise ToolError(f"No ticket {ticket_id}.")
    notes = rows("SELECT author, body FROM ticket_notes WHERE ticket_id = %s ORDER BY note_id", (ticket_id,))
    return Ticket(ticket_id=ticket_id, order_id=t[0]["order_id"], subject=t[0]["subject"],
                  status=t[0]["status"], notes=[f"{n['author']}: {n['body']}" for n in notes])


WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)


@mcp.tool(annotations=WRITE)
@audited
def open_ticket(order_id: str, subject: str, note: str) -> Ticket:
    """Open a support ticket for an order, with a first note describing the customer's problem."""
    order_id = check_id(order_id, "order id")
    _order_row(order_id)
    with connect() as conn:
        tid = conn.execute("INSERT INTO tickets (order_id, subject) VALUES (%s, %s) RETURNING ticket_id",
                           (order_id, subject.strip()[:200])).fetchone()["ticket_id"]
        conn.execute("INSERT INTO ticket_notes (ticket_id, author, body) VALUES (%s, %s, %s)",
                     (tid, ACTOR, note.strip()))
    return _ticket(tid)


@mcp.tool(annotations=WRITE)
@audited
def add_ticket_note(ticket_id: int, note: str, status: TicketStatus | None = None) -> Ticket:
    """Add a note to a ticket and optionally change its status (open, waiting_on_customer, resolved)."""
    _ticket(ticket_id)
    with connect() as conn:
        conn.execute("INSERT INTO ticket_notes (ticket_id, author, body) VALUES (%s, %s, %s)",
                     (ticket_id, ACTOR, note.strip()))
        if status is not None:
            conn.execute("UPDATE tickets SET status = %s, updated_at = now() WHERE ticket_id = %s",
                         (status.value, ticket_id))
    return _ticket(ticket_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
