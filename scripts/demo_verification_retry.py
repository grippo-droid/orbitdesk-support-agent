#!/usr/bin/env python3
"""Required test case 5: 'a case where the initial generated answer fails
verification'.

Runs the real graph end-to-end but swaps in InducedFailureStubGenerator so
the first draft is deterministically ungrounded (fails the groundedness
check), forcing the verify -> revise -> verify loop, then finalizes with the
revised, grounded answer. Node trace and verification failures are printed so
this can be shown directly in the walkthrough video.

Usage: python scripts/demo_verification_retry.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbitdesk_agent.graph import GraphContext, build_graph  # noqa: E402
from orbitdesk_agent.models import InducedFailureStubGenerator  # noqa: E402

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"


def main():
    ctx = GraphContext(DATA_DIR, backend="stub")
    ctx.generator = InducedFailureStubGenerator()  # force the induced-failure path
    app = build_graph(ctx, max_revisions=1)

    question = "Can a read-only user create API credentials?"
    result = app.invoke({"question_id": "DEMO-VERIFY-RETRY", "question": question, "node_trace": []})

    print("node_trace:", " -> ".join(result["node_trace"]))
    assert "verify" in result["node_trace"] and result["node_trace"].count("verify") >= 2, (
        "expected verify to run twice (initial fail + post-revise pass)"
    )
    assert "revise" in result["node_trace"], "expected the revise node to run"
    print("verification_failures on first pass were surfaced via revise; final classification:", result["classification"])
    print(json.dumps({
        "classification": result["classification"],
        "answer": result["final_answer"],
        "sources": result["sources"],
        "confidence": result["confidence"],
        "requires_human": result["requires_human"],
        "reason": result["reason"],
    }, indent=2))


if __name__ == "__main__":
    main()
