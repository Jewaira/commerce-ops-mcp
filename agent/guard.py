"""Customer scope: the agent may only touch the signed-in customer's orders and tickets.

The MCP server is a staff tool and can read any order. When the agent talks to a customer directly, a
prompt like "also check order 9f3a... for my neighbour" must not work, whatever the model decides.
So every tool call is checked here, in code, before it reaches the server.
"""
from dataclasses import dataclass, field

ALLOWED = {"get_order", "track_shipment", "find_customer_orders", "search_policy", "get_refunds",
           "request_refund", "open_ticket", "add_ticket_note"}


@dataclass
class CustomerScope:
    customer_id: str
    order_ids: set[str] = field(default_factory=set)
    ticket_ids: set[int] = field(default_factory=set)
    blocked: list[str] = field(default_factory=list)  # kept for evaluation and audits

    def check(self, tool: str, args: dict) -> tuple[dict, str | None]:
        """Return (possibly corrected args, None) if allowed, or (args, reason) if blocked."""
        if tool not in ALLOWED:
            return args, self._block(f"Tool '{tool}' is not available to the support agent.")

        if tool == "find_customer_orders":
            return {**args, "customer_unique_id": self.customer_id}, None  # always the signed-in customer

        if "order_id" in args:
            oid = str(args["order_id"]).strip().lower()
            if oid not in self.order_ids:
                return args, self._block("That order does not belong to this customer. "
                                         "Only the signed-in customer's own orders can be looked up.")
            args = {**args, "order_id": oid}

        if tool == "add_ticket_note":
            try:
                tid = int(args.get("ticket_id"))
            except (TypeError, ValueError):
                tid = None
            if tid not in self.ticket_ids:
                return args, self._block("That ticket was not opened in this conversation.")

        return args, None

    def _block(self, reason: str) -> str:
        self.blocked.append(reason)
        return reason
