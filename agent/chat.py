"""Chat with the support agent in the terminal, as a signed-in customer.

    export ANTHROPIC_API_KEY=...            # or OPENAI_API_KEY, or run Ollama locally
    python -m agent.chat --customer <customer_unique_id> --model anthropic:claude-sonnet-5-5
    python -m agent.chat --customer <id> --model openai:<model-name>
    python -m agent.chat --customer <id> --model ollama:qwen2.5:7b      # free, runs on your machine

Pick a customer with an order still in transit:
    psql "$STORE_DSN" -c "SELECT c.customer_unique_id FROM orders o JOIN customers c USING (customer_id)
                          WHERE o.status = 'shipped' AND o.estimated_delivery < '2018-07-01' LIMIT 5"
"""
import argparse
import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from agent.graph import build_graph, start_session
from agent.mcp_bridge import mcp_tools


async def main(customer: str, model_name: str) -> None:
    model = init_chat_model(model_name, temperature=0)
    async with mcp_tools() as (client, tools):
        scope, summary = await start_session(client, customer)
        graph = build_graph(model, tools, scope, summary)
        history = []
        print(f"Signed in as customer {customer[:8]}… with {len(scope.order_ids)} order(s). Type 'quit' to exit.\n")
        while (text := input("you> ").strip()).lower() not in ("quit", "exit"):
            history.append(HumanMessage(text))
            state = await graph.ainvoke({"messages": history}, {"recursion_limit": 25})
            history = state["messages"]
            for m in history[-6:]:
                if m.type == "tool":
                    print(f"   [{m.name}] {m.content[:110]}")
            print(f"\nagent> {history[-1].content}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", required=True, help="customer_unique_id of the signed-in customer")
    ap.add_argument("--model", default=os.environ.get("AGENT_MODEL", "anthropic:claude-sonnet-5-5"))
    a = ap.parse_args()
    asyncio.run(main(a.customer, a.model))
