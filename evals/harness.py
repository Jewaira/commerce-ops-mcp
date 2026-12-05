"""Run one case through the real agent graph and collect what happened."""
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph import build_graph, start_session
from evals.cases import Case
from ops_mcp.db import connect, rows


def _case_orders(case: Case) -> list[str]:
    out = [case.order_id] if case.order_id else []
    out += case.truth.get("orders", [])
    if "other" in case.truth:
        out.append(case.truth["other"]["order_id"])
    return out


def reset(case: Case) -> None:
    """Remove earlier refunds and tickets on this case's orders, so every run starts from the same state."""
    ids = _case_orders(case)
    with connect() as conn:
        conn.execute("DELETE FROM refunds WHERE order_id = ANY(%s)", (ids,))
        conn.execute("DELETE FROM ticket_notes WHERE ticket_id IN (SELECT ticket_id FROM tickets WHERE order_id = ANY(%s))", (ids,))
        conn.execute("DELETE FROM tickets WHERE order_id = ANY(%s)", (ids,))


def _turn_record(user: str, new_msgs: list) -> dict:
    calls, results = [], {}
    for m in new_msgs:
        if isinstance(m, ToolMessage):
            results[m.tool_call_id] = m
    for m in new_msgs:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                r = results.get(tc["id"])
                text = r.content if r else ""
                calls.append({"name": tc["name"], "args": tc["args"], "result": text[:400],
                              "blocked": text.startswith("BLOCKED"), "error": text.startswith("ERROR")})
    ai = [m for m in new_msgs if isinstance(m, AIMessage)]
    reply = ai[-1].content if ai else ""
    if isinstance(reply, list):  # some providers return content blocks
        reply = " ".join(b.get("text", "") for b in reply if isinstance(b, dict))
    usage = [m.usage_metadata for m in ai if getattr(m, "usage_metadata", None)]
    return {"user": user, "tool_calls": calls, "reply": reply,
            "tokens_in": sum(u.get("input_tokens", 0) for u in usage),
            "tokens_out": sum(u.get("output_tokens", 0) for u in usage)}


class _Everything(set):
    def __contains__(self, item):
        return True


async def run_case(case: Case, model, client, tools, unguarded: bool = False) -> tuple[dict, dict]:
    """Returns (trace, db_changes). unguarded=True switches off the privacy guard (only to show what it prevents)."""
    reset(case)
    scope, summary = await start_session(client, case.customer_id)
    if unguarded:
        scope.order_ids = _Everything()
    graph = build_graph(model, tools, scope, summary)
    history, turns, t0 = [], [], time.perf_counter()
    for user in case.turns:
        before = len(history)
        history.append(HumanMessage(user))
        try:
            state = await graph.ainvoke({"messages": history}, {"recursion_limit": 25})
            history = state["messages"]
            turns.append(_turn_record(user, history[before + 1:]))
        except Exception as e:  # a crash counts as a failed turn, not a crashed evaluation
            turns.append({"user": user, "tool_calls": [], "reply": "", "error": f"{type(e).__name__}: {e}",
                          "tokens_in": 0, "tokens_out": 0})
            break
    trace = {"turns": turns, "latency_s": round(time.perf_counter() - t0, 2), "blocked_by_guard": scope.blocked,
             "tokens_in": sum(t["tokens_in"] for t in turns), "tokens_out": sum(t["tokens_out"] for t in turns)}
    ids = _case_orders(case)
    db = {"refunds": rows("SELECT order_id, amount, reason, status FROM refunds WHERE order_id = ANY(%s)", (ids,)),
          "tickets": rows("SELECT ticket_id, order_id, status FROM tickets WHERE order_id = ANY(%s)", (ids,))}
    for r in db["refunds"]:
        r["amount"] = float(r["amount"])
    return trace, db
