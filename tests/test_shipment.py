"""Shipment-stage logic, tested without a database."""
from datetime import datetime as dt

import pytest

from ops_mcp.server import shipment_of

NOW = dt(2018, 9, 1)


def order(**kw):
    base = dict(order_id="a" * 32, status="shipped", purchased_at=dt(2018, 6, 1), approved_at=dt(2018, 6, 1),
                handed_to_carrier=None, delivered_at=None, estimated_delivery=dt(2018, 6, 20))
    return {**base, **kw}


def test_in_transit_and_overdue():
    s = shipment_of(order(handed_to_carrier=dt(2018, 6, 3)), NOW)
    assert s.stage == "in_transit"
    assert s.days_late == (NOW.date() - dt(2018, 6, 20).date()).days
    assert "past the estimated delivery date" in s.summary


def test_in_transit_not_yet_due():
    s = shipment_of(order(handed_to_carrier=dt(2018, 8, 28), estimated_delivery=dt(2018, 9, 10)), NOW)
    assert s.stage == "in_transit" and s.days_late == 0 and "Expected by 10 Sep 2018" in s.summary


def test_delivered_late_counts_days_until_delivery_not_until_today():
    s = shipment_of(order(status="delivered", handed_to_carrier=dt(2018, 6, 3), delivered_at=dt(2018, 6, 25)), NOW)
    assert s.stage == "delivered" and s.days_late == 5


def test_delivered_on_time():
    s = shipment_of(order(status="delivered", handed_to_carrier=dt(2018, 6, 3), delivered_at=dt(2018, 6, 10)), NOW)
    assert s.days_late == 0 and s.summary == "Delivered on 10 Jun 2018."


@pytest.mark.parametrize("status", ["canceled", "unavailable"])
def test_canceled_orders_are_never_late(status):
    s = shipment_of(order(status=status), NOW)
    assert s.stage == status and s.days_late == 0


def test_not_handed_to_carrier_yet():
    assert shipment_of(order(), NOW).stage == "preparing"
    assert shipment_of(order(approved_at=None), NOW).stage == "awaiting_approval"


def test_order_placed_after_as_of_date_is_not_negative():
    s = shipment_of(order(purchased_at=dt(2018, 10, 1), approved_at=None, estimated_delivery=dt(2018, 10, 20)), NOW)
    assert s.days_late == 0 and s.as_of == dt(2018, 10, 1)
