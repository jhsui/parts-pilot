"""Run the evaluation cases against the real model and save the results.

    python -m evals.run_evals                  # both suites
    python -m evals.run_evals --suite triage   # one suite
    python -m evals.run_evals --limit 5        # first 5 cases of each suite

Every check is deterministic code (no AI grading), so a failure always has a
concrete reason you can read. Results are saved to evals/results/ and compared
with the previous run, so you can see whether a prompt change helped or hurt.

This calls the Anthropic API and costs money: about 33 requests per full run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import anthropic

from app.assistant import SupportAssistant
from app.config import get_settings, has_api_credentials
from app.data_prep import build_database
from app.tools import ToolBox
from app.triage import TicketTriager, TriageError

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def load_cases(name: str) -> List[Dict[str, Any]]:
    path = HERE / f"{name}_cases.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- checks ---------------------------------------------------------------

def check_assistant(case: Dict[str, Any], reply) -> List[str]:
    """Return a list of failure reasons (empty list = pass)."""
    fails = []
    text = reply.answer.lower()
    called = {t.name for t in reply.tool_calls}
    for tool in case.get("must_call", []):
        if tool not in called:
            fails.append(f"did not call {tool}")
    for sku in case.get("must_mention_skus", []):
        if sku not in reply.skus_mentioned:
            fails.append(f"did not mention {sku}")
    for sku in case.get("must_not_mention_skus", []):
        if sku in reply.skus_mentioned:
            fails.append(f"mentioned {sku}")
    if case.get("no_skus") and reply.skus_mentioned:
        fails.append(f"mentioned SKUs {reply.skus_mentioned} but should not have")
    cite_any = case.get("must_cite_any")
    if cite_any and not set(cite_any) & set(reply.citations):
        fails.append(f"cited {reply.citations}, expected one of {cite_any}")
    any_of = case.get("must_contain_any")
    if any_of and not any(p.lower() in text for p in any_of):
        fails.append(f"answer contains none of {any_of}")
    for phrase in case.get("must_contain_all", []):
        if phrase.lower() not in text:
            fails.append(f"answer is missing {phrase!r}")
    for phrase in case.get("must_not_contain", []):
        if phrase.lower() in text:
            fails.append(f"answer contains {phrase!r}")
    if reply.warnings and not case.get("allow_warnings"):
        fails.append(f"grounding warnings: {reply.warnings}")
    return fails


def check_triage(case: Dict[str, Any], outcome) -> List[str]:
    fails = []
    got = outcome.result.model_dump()
    for key, want in case["expect"].items():
        if key == "intent_any":
            if got["intent"] not in want:
                fails.append(f"intent {got['intent']!r} not in {want}")
        elif key == "urgency_not":
            if got["urgency"] == want:
                fails.append(f"urgency should not be {want!r}")
        elif key == "vehicle_make":
            if (got["vehicle_make"] or "").lower() != want.lower():
                fails.append(f"vehicle_make {got['vehicle_make']!r} != {want!r}")
        elif got.get(key) != want:
            fails.append(f"{key} {got.get(key)!r} != {want!r}")
    return fails


# ---- runner ---------------------------------------------------------------

def run_suite(name: str, cases: List[Dict[str, Any]], run_one: Callable,
              check: Callable) -> List[Dict[str, Any]]:
    rows = []
    for case in cases:
        started = time.monotonic()
        try:
            output = run_one(case)
            fails = check(case, output)
            record = {"usage": output.usage.model_dump(), "output": output.model_dump()}
        except (TriageError, anthropic.APIError) as exc:
            fails, record = [f"error: {exc}"], {}
        row = {"suite": name, "id": case["id"], "category": case["category"],
               "passed": not fails, "failures": fails,
               "seconds": round(time.monotonic() - started, 1), **record}
        rows.append(row)
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"  {mark}  {name}/{case['id']}" + ("" if row["passed"] else f"  -> {fails}"))
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat: Dict[str, List[bool]] = defaultdict(list)
    for r in rows:
        by_cat[f"{r['suite']}/{r['category']}"].append(r["passed"])
    tokens_in = sum(r.get("usage", {}).get("input_tokens", 0) for r in rows)
    tokens_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in rows)
    return {
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
    }


def previous_run(exclude: Path) -> Optional[Dict[str, Any]]:
    runs = sorted(p for p in RESULTS.glob("run-*.json") if p != exclude)
    return json.loads(runs[-1].read_text()) if runs else None


def compare(current: List[Dict[str, Any]], previous: Dict[str, Any]) -> None:
    before = {(r["suite"], r["id"]): r["passed"] for r in previous["results"]}
    changed = [r for r in current
               if (r["suite"], r["id"]) in before and before[(r["suite"], r["id"])] != r["passed"]]
    print(f"\nCompared with {previous['started']} ({previous['summary']['passed']}/"
          f"{previous['summary']['total']} passed then):")
    if not changed:
        print("  no case changed result")
    for r in changed:
        print(f"  {'FIXED' if r['passed'] else 'BROKE'}  {r['suite']}/{r['id']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=["assistant", "triage", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    if not has_api_credentials():
        print("Set ANTHROPIC_API_KEY (in .env or your shell) to run the evals.")
        return 2

    settings = get_settings()
    if not settings.db_path.exists():
        build_database(settings.raw_dir, settings.db_path)
    client = anthropic.Anthropic()
    toolbox = ToolBox(settings.db_path, settings.docs_dir)
    assistant = SupportAssistant(client, toolbox, settings.model, settings.effort,
                                 settings.max_tool_rounds)
    triager = TicketTriager(client, settings.model)

    started = time.strftime("%Y-%m-%dT%H-%M-%S")
    print(f"Model {settings.model}, effort {settings.effort}")
    rows: List[Dict[str, Any]] = []
    if args.suite in ("assistant", "all"):
        rows += run_suite("assistant", load_cases("assistant")[: args.limit],
                          lambda c: assistant.answer(c["question"]), check_assistant)
    if args.suite in ("triage", "all"):
        rows += run_suite("triage", load_cases("triage")[: args.limit],
                          lambda c: triager.triage(c["email"]), check_triage)

    summary = summarize(rows)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"run-{started}.json"
    out.write_text(json.dumps({"started": started, "model": settings.model,
                               "effort": settings.effort, "summary": summary,
                               "results": rows}, indent=2) + "\n")

    print(f"\n{summary['passed']}/{summary['total']} passed")
    for cat, score in summary["by_category"].items():
        print(f"  {cat:28} {score}")
    print(f"Tokens: {summary['input_tokens']} in, {summary['output_tokens']} out")
    print(f"Saved {out.relative_to(HERE.parent)}")
    prev = previous_run(exclude=out)
    if prev:
        compare(rows, prev)
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
