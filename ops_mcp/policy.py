"""Refund rules from ops_mcp/refund_policy.md, enforced in code.

The model can ask for anything. These checks decide what is actually allowed.
"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from mcp.server.mcpserver.exceptions import ToolError


class PolicyBlocked(ToolError):
    """A request the policy does not allow. Logged as 'blocked' in the audit log."""


class Reason(str, Enum):
    canceled_order = "canceled_order"
    late_delivery = "late_delivery"
    not_delivered = "not_delivered"
    damaged_or_wrong_item = "damaged_or_wrong_item"


LOST_AFTER_DAYS = 30        # not delivered this many days after the estimate = lost
DAMAGE_WINDOW_DAYS = 30     # damage claims accepted this many days after delivery


@dataclass
class OrderMoney:
    status: str
    stage: str               # from track_shipment
    days_late: int
    delivered_at: datetime | None
    items_total: float
    freight_total: float
    amount_paid: float
    already_refunded: float  # approved + pending
    has_pending: bool


def refund_ceiling(o: OrderMoney, reason: Reason, now: datetime) -> tuple[float, str]:
    """Largest refund the policy allows for this order and reason, plus the rule that applied."""
    if o.has_pending:
        raise PolicyBlocked("This order already has a pending refund request. Wait for the payments team's decision.")
    if o.amount_paid <= 0:
        raise PolicyBlocked("Nothing was paid for this order, so there is nothing to refund.")

    if reason is Reason.canceled_order:
        if o.status not in ("canceled", "unavailable"):
            raise PolicyBlocked(f"The order is '{o.status}', not canceled or unavailable.")
        cap, rule = o.amount_paid, "Canceled or unavailable order: up to the full amount paid."

    elif reason is Reason.late_delivery:
        if o.days_late < 1:
            raise PolicyBlocked("The order is not late: it was delivered, or is still due, by the estimated date.")
        cap, rule = o.freight_total, "Late delivery: up to the freight paid."

    elif reason is Reason.not_delivered:
        if o.stage == "delivered":
            raise PolicyBlocked("The order is recorded as delivered.")
        if o.days_late < LOST_AFTER_DAYS:
            raise PolicyBlocked(f"Only {o.days_late} day(s) past the estimate; an order counts as lost after "
                                f"{LOST_AFTER_DAYS} days. A late-delivery refund of the freight may apply instead.")
        cap, rule = o.amount_paid, f"Not delivered {LOST_AFTER_DAYS}+ days after the estimate: up to the full amount paid."

    elif reason is Reason.damaged_or_wrong_item:
        if o.delivered_at is None:
            raise PolicyBlocked("The order has not been delivered, so a damage claim does not apply yet.")
        age = (now.date() - o.delivered_at.date()).days
        if age > DAMAGE_WINDOW_DAYS:
            raise PolicyBlocked(f"Delivered {age} days ago; damage claims are accepted within {DAMAGE_WINDOW_DAYS} days.")
        cap, rule = o.items_total, "Damaged or wrong item: up to the item prices (freight excluded)."

    else:  # pragma: no cover
        raise PolicyBlocked(f"Unknown reason {reason}.")

    cap = round(min(cap, o.amount_paid - o.already_refunded), 2)
    if cap <= 0:
        raise PolicyBlocked("The customer has already been refunded the maximum for this order.")
    return cap, rule
