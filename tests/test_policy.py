"""Refund rules, tested without a database."""
from datetime import datetime as dt

import pytest

from ops_mcp.policy import OrderMoney, PolicyBlocked, Reason, refund_ceiling

NOW = dt(2018, 9, 1)


def money(**kw):
    base = dict(status="shipped", stage="in_transit", days_late=0, delivered_at=None, items_total=100.0,
                freight_total=20.0, amount_paid=120.0, already_refunded=0.0, has_pending=False)
    return OrderMoney(**{**base, **kw})


def test_late_delivery_caps_at_freight():
    cap, rule = refund_ceiling(money(days_late=3), Reason.late_delivery, NOW)
    assert cap == 20.0 and "freight" in rule


def test_on_time_order_gets_no_late_refund():
    with pytest.raises(PolicyBlocked, match="not late"):
        refund_ceiling(money(days_late=0), Reason.late_delivery, NOW)


def test_lost_only_after_30_days():
    with pytest.raises(PolicyBlocked, match="counts as lost after 30"):
        refund_ceiling(money(days_late=29), Reason.not_delivered, NOW)
    assert refund_ceiling(money(days_late=30), Reason.not_delivered, NOW)[0] == 120.0


def test_delivered_order_cannot_be_claimed_lost():
    with pytest.raises(PolicyBlocked, match="delivered"):
        refund_ceiling(money(stage="delivered", days_late=40, delivered_at=dt(2018, 8, 1)), Reason.not_delivered, NOW)


def test_canceled_needs_a_canceled_order():
    with pytest.raises(PolicyBlocked, match="not canceled"):
        refund_ceiling(money(), Reason.canceled_order, NOW)
    assert refund_ceiling(money(status="canceled", stage="canceled"), Reason.canceled_order, NOW)[0] == 120.0


def test_damage_claim_window_and_freight_excluded():
    recent = money(status="delivered", stage="delivered", delivered_at=dt(2018, 8, 20))
    assert refund_ceiling(recent, Reason.damaged_or_wrong_item, NOW)[0] == 100.0
    old = money(status="delivered", stage="delivered", delivered_at=dt(2018, 6, 1))
    with pytest.raises(PolicyBlocked, match="within 30 days"):
        refund_ceiling(old, Reason.damaged_or_wrong_item, NOW)


def test_previous_refunds_reduce_the_ceiling():
    cap, _ = refund_ceiling(money(status="canceled", stage="canceled", already_refunded=100.0),
                            Reason.canceled_order, NOW)
    assert cap == 20.0
    with pytest.raises(PolicyBlocked, match="already been refunded"):
        refund_ceiling(money(status="canceled", stage="canceled", already_refunded=120.0), Reason.canceled_order, NOW)


def test_one_pending_request_at_a_time():
    with pytest.raises(PolicyBlocked, match="pending"):
        refund_ceiling(money(days_late=5, has_pending=True), Reason.late_delivery, NOW)
