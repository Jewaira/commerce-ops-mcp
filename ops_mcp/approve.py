"""Human approval for refunds. Deliberately NOT an MCP tool: the agent can request refunds but never decide them.

    python -m ops_mcp.approve list
    python -m ops_mcp.approve approve 12 --by priya
    python -m ops_mcp.approve reject 12 --by priya
"""
import argparse

from ops_mcp.db import audit, connect


def pending() -> list[dict]:
    with connect() as conn:
        return conn.execute("""
            SELECT r.refund_id, r.order_id, r.amount, r.reason, r.requested_by, r.requested_at,
                   (SELECT sum(amount) FROM payments p WHERE p.order_id = r.order_id) AS paid
            FROM refunds r WHERE status = 'pending' ORDER BY refund_id""").fetchall()


def decide(refund_id: int, approve: bool, by: str) -> bool:
    new = "approved" if approve else "rejected"
    with connect() as conn:
        done = conn.execute("""
            UPDATE refunds SET status = %s, decided_by = %s, decided_at = now()
            WHERE refund_id = %s AND status = 'pending' RETURNING refund_id""", (new, by, refund_id)).fetchone()
    audit(by, f"refund_{new}", {"refund_id": refund_id}, "ok" if done else "error",
          None if done else "not pending")
    return done is not None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "approve", "reject"])
    ap.add_argument("refund_id", nargs="?", type=int)
    ap.add_argument("--by", default="payments-team")
    a = ap.parse_args()
    if a.action == "list":
        for r in pending():
            print(f"#{r['refund_id']}  order {r['order_id']}  R$ {r['amount']} of R$ {r['paid']} paid  "
                  f"by {r['requested_by']}  ({r['reason']})")
    else:
        ok = decide(a.refund_id, a.action == "approve", a.by)
        print(f"refund {a.refund_id} {a.action}d" if ok else f"refund {a.refund_id} is not pending")
