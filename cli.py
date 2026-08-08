#!/usr/bin/env python3
"""CLI entry point for the OrbitDesk support agent.

Examples
--------
Run all sample questions with the real local Hugging Face models:
    python cli.py --backend hf --all

Ask a single question:
    python cli.py --backend hf --question "Can a read-only user create API credentials?"

Run with the offline stub backend (no model download, used for fast local
demos / CI where huggingface.co is not reachable):
    python cli.py --backend stub --all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from orbitdesk_agent.graph import GraphContext, build_graph  # noqa: E402

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"


def run_one(app, ctx: GraphContext, question_id: str, question: str) -> dict:
    start = time.perf_counter()
    result = app.invoke(
        {
            "question_id": question_id,
            "question": question,
            "node_trace": [],
        }
    )
    latency = time.perf_counter() - start
    return {
        "question_id": question_id,
        "question": question,
        "latency_s": round(latency, 3),
        "node_trace": result.get("node_trace", []),
        "response": {
            "classification": result.get("classification"),
            "answer": result.get("final_answer"),
            "sources": result.get("sources", []),
            "confidence": result.get("confidence"),
            "requires_human": result.get("requires_human"),
            "reason": result.get("reason"),
            "clarification_question": result.get("clarification_question"),
            "warnings": result.get("warnings", []),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="OrbitDesk local support agent")
    parser.add_argument("--backend", choices=["hf", "stub"], default="hf")
    parser.add_argument("--question", help="Ask a single ad-hoc question")
    parser.add_argument("--all", action="store_true", help="Run every question in data/sample_questions.json")
    parser.add_argument("--max-revisions", type=int, default=1)
    parser.add_argument("--out", help="Optional path to write JSON results to")
    args = parser.parse_args()

    print(f"[setup] loading corpus and building '{args.backend}' backend models ...")
    setup_start = time.perf_counter()
    ctx = GraphContext(DATA_DIR, backend=args.backend)
    app = build_graph(ctx, max_revisions=args.max_revisions)
    setup_time = time.perf_counter() - setup_start
    embed_load = getattr(ctx.embedder, "load_time_s", 0.0)
    gen_load = getattr(ctx.generator, "load_time_s", 0.0)
    print(
        f"[setup] done in {setup_time:.2f}s "
        f"(embedder load {embed_load:.2f}s, generator load {gen_load:.2f}s, "
        f"corpus embedding {getattr(ctx, 'corpus_embed_time_s', 0.0):.2f}s "
        f"over {len(ctx.chunks)} chunks)\n"
        f"[setup] embedding model:  {ctx.embedder.model_name} "
        f"(revision {getattr(ctx.embedder, 'revision', 'n/a')})\n"
        f"[setup] generation model: {getattr(ctx.generator, 'model_name', 'n/a')} "
        f"(revision {getattr(ctx.generator, 'revision', 'n/a')})"
    )

    results = []
    if args.question:
        results.append(run_one(app, ctx, "AD-HOC", args.question))
    if args.all or not args.question:
        with open(DATA_DIR / "sample_questions.json", encoding="utf-8") as f:
            data = json.load(f)
        for item in data["questions"]:
            results.append(run_one(app, ctx, item["question_id"], item["question"]))

    for r in results:
        print("\n" + "=" * 80)
        print(f"[{r['question_id']}] {r['question']}")
        print(f"nodes executed: {' -> '.join(r['node_trace'])}")
        print(f"latency: {r['latency_s']}s")
        print(json.dumps(r["response"], indent=2))

    # Latency summary - the numbers quoted in README.md come from here.
    latencies = sorted(r["latency_s"] for r in results)
    if latencies:
        mean = sum(latencies) / len(latencies)
        print("\n" + "=" * 80)
        print(
            f"[latency] n={len(latencies)}  mean={mean:.3f}s  "
            f"min={latencies[0]:.3f}s  max={latencies[-1]:.3f}s"
        )
        for r in results:
            print(f"[latency]   {r['question_id']:<8} {r['latency_s']:>7.3f}s  "
                  f"({' -> '.join(r['node_trace'])})")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[done] wrote {len(results)} result(s) to {args.out}")


if __name__ == "__main__":
    main()
