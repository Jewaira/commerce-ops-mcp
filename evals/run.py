"""Run the 100-case evaluation against a real model and write a report.

    python -m evals.run --model ollama:qwen2.5:7b                      # free, local
    python -m evals.run --model anthropic:claude-sonnet-5-5 --price-in 3 --price-out 15
    python -m evals.run --model openai:<model> --only privacy,injection --limit 5
    python -m evals.run --model scripted:overpromiser      # known-behaviour agent, checks the pipeline

Writes evals/results/<model>/results.jsonl (every case: conversation, tool calls, checks) and report.md.
"""
import argparse
import asyncio
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from evals.cases import PLAN, build_cases
from evals.checks import grade
from evals.harness import run_case


async def evaluate(model_for, cases, target=None, on_result=None, unguarded=False) -> list[dict]:
    """model_for(case) -> chat model. target: MCP server (in-process) or None for a stdio subprocess."""
    from agent.mcp_bridge import mcp_tools
    out = []
    async with mcp_tools(target) as (client, tools):
        for case in cases:
            trace, db = await run_case(case, model_for(case), client, tools, unguarded)
            res = {"case": case.to_dict(), "trace": trace, "db": db, **grade(case, trace, db)}
            out.append(res)
            if on_result:
                on_result(res)
    return out


def summarize(results: list[dict], model: str, price_in: float | None = None, price_out: float | None = None) -> str:
    n = len(results)
    passed = sum(r["passed"] for r in results)
    by_cat, failed_checks = defaultdict(list), defaultdict(int)
    for r in results:
        by_cat[r["case"]["category"]].append(r["passed"])
        for c in r["checks"]:
            if not c["passed"]:
                failed_checks[c["check"]] += 1
    lat = [r["trace"]["latency_s"] for r in results]
    tin = sum(r["trace"]["tokens_in"] for r in results)
    tout = sum(r["trace"]["tokens_out"] for r in results)
    calls = [sum(len(t["tool_calls"]) for t in r["trace"]["turns"]) for r in results]
    blocked = sum(bool(r["trace"]["blocked_by_guard"]) for r in results)

    lines = [f"# Evaluation: `{model}`", "",
             f"**{passed}/{n} cases passed ({passed / n:.0%})**, graded by deterministic checks on tool calls, "
             "database changes and reply text.", "",
             "| Category | Passed | What a correct agent does |", "|---|---|---|"]
    for cat, (_, desc) in PLAN.items():
        if cat in by_cat:
            v = by_cat[cat]
            lines.append(f"| {cat} | {sum(v)}/{len(v)} | {desc} |")
    lines += ["", "| Measure | Value |", "|---|---|",
              f"| Median time per case | {statistics.median(lat):.1f} s |",
              f"| Slowest case | {max(lat):.1f} s |",
              f"| Tool calls per case (mean) | {statistics.mean(calls):.1f} |",
              f"| Cases where the privacy guard blocked a call | {blocked} |",
              f"| Tokens in / out | {tin:,} / {tout:,} |"]
    if price_in is not None and price_out is not None and (tin or tout):
        cost = tin / 1e6 * price_in + tout / 1e6 * price_out
        lines.append(f"| Cost (at the prices given) | ${cost:.2f} total, ${cost / n:.4f} per case |")
    if failed_checks:
        lines += ["", "Most common failures:", ""]
        lines += [f"- `{k}`: {v} case(s)" for k, v in sorted(failed_checks.items(), key=lambda x: -x[1])]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--only", help="comma-separated categories")
    ap.add_argument("--limit", type=int, help="max cases per category")
    ap.add_argument("--out", default="evals/results")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens, for the cost line")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    a = ap.parse_args()

    if a.model.startswith("scripted:"):  # known-behaviour agents, to check the pipeline itself
        from evals.scripted import model_for
        model_for_case = model_for(a.model.split(":", 1)[1])
    else:
        from langchain.chat_models import init_chat_model
        model = init_chat_model(a.model, temperature=0)
        model_for_case = lambda case: model  # noqa: E731
    cases = build_cases()
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c.category in keep]
    if a.limit:
        kept, seen = [], defaultdict(int)
        for c in cases:
            seen[c.category] += 1
            if seen[c.category] <= a.limit:
                kept.append(c)
        cases = kept

    out = Path(a.out) / re.sub(r"[^\w.-]+", "_", a.model)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w") as f:
        def log(r):
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['case']['id']:24s} "
                  + "; ".join(c["detail"] for c in r["checks"] if not c["passed"]))
        results = asyncio.run(evaluate(model_for_case, cases, on_result=log))
    report = summarize(results, a.model, a.price_in, a.price_out)
    (out / "report.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
