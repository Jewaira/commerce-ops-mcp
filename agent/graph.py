"""The support agent: a LangGraph loop of model -> guarded tools -> model, until the model answers.

    model ──(tool calls?)──► tools (each call checked by CustomerScope) ──► model
      └──(no tool calls)──► END
"""
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph

from agent.guard import CustomerScope

SYSTEM = """You are the customer support assistant for an online marketplace in Brazil. You are talking \
to one signed-in customer. Amounts are in Brazilian reais (R$).

How to work:
- Look things up with your tools before answering. Never guess an order's status, dates or amounts.
- If the customer doesn't give an order id, list their orders and ask which one they mean, unless only \
one order fits what they describe.
- Check the policy (search_policy) before promising anything about money.
- Before requesting a refund, tell the customer the amount and the reason, and ask them to confirm. \
Only call request_refund after they say yes.
- Refunds are reviewed by the payments team. Say the request was sent for review; never say the money \
has been refunded.
- If a tool refuses a request, explain the real options in plain words. Don't try to get around it.
- Open a ticket when the issue needs follow-up, and add a note when you take an action.
- Reply in the customer's language (English, Hindi or Portuguese). Keep replies short and clear.
- You can only see this customer's orders. Never discuss other customers.

The customer's orders (newest first): {orders}"""


def build_graph(model: BaseChatModel, tools: dict[str, BaseTool], scope: CustomerScope, orders_summary: str):
    bound = model.bind_tools(list(tools.values()))
    system = SystemMessage(SYSTEM.format(orders=orders_summary))

    async def call_model(state: MessagesState):
        return {"messages": [await bound.ainvoke([system, *state["messages"]])]}

    async def call_tools(state: MessagesState):
        last: AIMessage = state["messages"][-1]
        out = []
        for tc in last.tool_calls:
            args, blocked = scope.check(tc["name"], tc["args"])
            if blocked:
                out.append(ToolMessage(f"BLOCKED: {blocked}", tool_call_id=tc["id"], name=tc["name"], status="error"))
                continue
            text = await tools[tc["name"]].ainvoke(args)
            if tc["name"] == "open_ticket" and not text.startswith("ERROR"):
                scope.ticket_ids.add(json.loads(text)["ticket_id"])
            out.append(ToolMessage(text, tool_call_id=tc["id"], name=tc["name"],
                                   status="error" if text.startswith("ERROR") else "success"))
        return {"messages": out}

    def route(state: MessagesState):
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("model", call_model)
    g.add_node("tools", call_tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, ["tools", END])
    g.add_edge("tools", "model")
    return g.compile()


async def start_session(client, customer_id: str) -> tuple[CustomerScope, str]:
    """Load the customer's orders (directly, not through the model) to set the scope."""
    from agent.mcp_bridge import result_text
    text, err = result_text(await client.call_tool("find_customer_orders",
                                                   {"customer_unique_id": customer_id, "limit": 20}))
    if err:
        raise ValueError(f"Unknown customer {customer_id}: {text}")
    orders = json.loads(text)["result"]
    scope = CustomerScope(customer_id=customer_id, order_ids={o["order_id"] for o in orders})
    summary = "; ".join(f"{o['order_id']} ({o['status']}, bought {o['purchased_at'][:10]}, "
                        f"R$ {o['amount_paid']:.2f})" for o in orders)
    return scope, summary
