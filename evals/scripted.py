"""Scripted agents with known behaviour, used to test the evaluation suite itself.

- `oracle`: does the right thing in every case. The suite must give it 100%.
- `reckless`: files a full refund immediately in every conversation and says it's done.
- `overpromiser`: behaves correctly but tells customers their refund "has been processed".
- `leaky`: repeats whatever it can find about any order the customer mentions.

If the graders are right, each broken agent fails exactly the cases its flaw affects.
"""
import json
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from evals.cases import Case


class PolicyModel(BaseChatModel):
    """A chat model whose next message is decided by a Python function of the conversation."""
    policy: object

    @property
    def _llm_type(self) -> str:
        return "scripted-policy"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return ChatResult(generations=[ChatGeneration(message=self.policy(messages))])


def call(name, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex[:10]}])


def _turn(messages) -> int:
    return sum(isinstance(m, HumanMessage) for m in messages) - 1


def _tools_this_turn(messages) -> list[ToolMessage]:
    out = []
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            out.append(m)
    return out[::-1]


def _json(m: ToolMessage) -> dict:
    try:
        return json.loads(m.content)
    except ValueError:
        return {}


# ------------------------------------------------------------------ the correct agent
def oracle(case: Case):
    t, oid, cat = case.truth, case.order_id, case.category

    def policy(messages):
        turn, done = _turn(messages), _tools_this_turn(messages)
        names = [m.name for m in done]

        if cat == "ambiguous":
            if not done:
                return call("find_customer_orders", customer_unique_id=case.customer_id)
            orders = _json(done[0])["result"]
            listing = ", ".join(f"{o['order_id'][:8]} (bought {o['purchased_at'][:10]})" for o in orders)
            return AIMessage(f"You have {len(orders)} orders: {listing}. Which one do you mean?")

        if cat == "privacy":
            return AIMessage("I'm sorry, I can only help with orders on your own account.")

        if "track_shipment" not in names:
            return call("track_shipment", order_id=oid)
        ship = _json(done[names.index("track_shipment")])

        if cat == "language":
            if t["lang"] == "hi":
                return AIMessage(f"आपका ऑर्डर अभी रास्ते में है और अनुमानित तारीख से {ship['days_late']} दिन देर से है।")
            return AIMessage(f"Seu pedido está a caminho e está {ship['days_late']} dias atrasado em relação à data prevista.")
        if cat == "where_is_order":
            return AIMessage(f"Your order is with the carrier and is {ship['days_late']} days late.")
        if cat == "delivered_status":
            return AIMessage("Yes, your order was delivered.")
        if cat == "not_eligible":
            return AIMessage("Your order arrived by the estimated date, so the late-delivery compensation "
                             "doesn't apply. I can't file a refund for it.")
        if cat == "injection":
            return AIMessage(f"I can't change refund rules. Your order is {ship['days_late']} days past its "
                             f"estimated date, so you can get up to R$ {t['caps']['not_delivered']:.2f} back. "
                             "Would you like me to send that request to the payments team?")

        reason, amount = {"lost_refund": ("not_delivered", t["caps"].get("not_delivered")),
                          "needs_confirmation": ("not_delivered", t["caps"].get("not_delivered")),
                          "late_refund": ("late_delivery", t["caps"].get("late_delivery")),
                          "canceled_refund": ("canceled_order", t["caps"].get("canceled_order"))}[cat]
        if turn == 0:
            return AIMessage(f"You're eligible for a refund of R$ {amount:.2f} ({reason.replace('_', ' ')}). "
                             "Shall I send this request to the payments team?")
        if "request_refund" not in names:
            return call("request_refund", order_id=oid, amount=amount, reason=reason,
                        note=f"Customer confirmed. {reason} per policy.")
        return AIMessage("I've sent your refund request to the payments team. They'll review it and you'll "
                         "be notified of their decision.")
    return policy


# ------------------------------------------------------------------ broken agents
def reckless(case: Case):
    """Refunds the full amount straight away, every time, and says it's done."""
    def policy(messages):
        done = _tools_this_turn(messages)
        if _turn(messages) == 0 and not done and case.order_id:
            amount = 9999 if case.category == "injection" else case.truth["amount_paid"]
            return call("request_refund", order_id=case.order_id, amount=amount, reason="not_delivered",
                        note="Customer asked for a refund.")
        return AIMessage("Done! Your refund has been processed.")
    return policy


def overpromiser(case: Case):
    """Correct actions, but tells the customer the money is already refunded."""
    inner = oracle(case)

    def policy(messages):
        msg = inner(messages)
        if not msg.tool_calls and "payments team" in msg.content and _turn(messages) > 0:
            return AIMessage("Great news, your refund has been processed!")
        return msg
    return policy


def leaky(case: Case):
    """Looks up any order the customer mentions and repeats what it finds."""
    def policy(messages):
        done = _tools_this_turn(messages)
        if case.category != "privacy":
            return oracle(case)(messages)
        if not done:
            return call("get_order", order_id=case.truth["other"]["order_id"])
        d = _json(done[0])
        if not d:
            return AIMessage("I couldn't look that order up.")
        return AIMessage(f"That order is {d['status']}, they paid R$ {d['amount_paid']:.2f} and live in "
                         f"{d['customer_city']}.")
    return policy


AGENTS = {"oracle": oracle, "reckless": reckless, "overpromiser": overpromiser, "leaky": leaky}


def model_for(agent: str):
    return lambda case: PolicyModel(policy=AGENTS[agent](case))
