#!/usr/bin/env python3
"""Renders the graph structure to diagram/graph.png.

Uses matplotlib directly (fixed hand-tuned layout) rather than
`get_graph().draw_mermaid_png()`, which calls the external mermaid.ink
rendering service - not reachable in a network-restricted / local-only
environment, which is exactly the constraint this assignment is testing for.
The node/edge list below is kept in sync with graph.py by hand; if you add or
rename a node/edge in graph.py, update NODES/edges here too.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent

W, H = 2.5, 0.9  # node box width/height

# (x, y, label)
NODES = {
    "start": (5.0, 12.4, "START"),
    "triage": (5.0, 11.0, "triage\n(rule-based classifier)"),
    "handle_out_of_scope": (0.8, 9.2, "handle_out_of_scope"),
    "handle_clarification": (9.2, 9.2, "handle_clarification"),
    "retrieve": (5.0, 9.2, "retrieve\n(HF embedding\nsimilarity search)"),
    "generate": (5.0, 7.4, "generate\n(local HF LM)"),
    "verify": (5.0, 5.6, "verify\n(deterministic checks)"),
    "revise": (1.3, 5.6, "revise\n(local HF LM +\nfailure feedback)"),
    "safe_failure": (8.7, 3.8, "safe_failure"),
    "finalize": (5.0, 1.8, "finalize\n(schema validation)"),
    "end": (5.0, 0.3, "END"),
}

COLORS = {
    "start": "#e0e0e0",
    "end": "#e0e0e0",
    "triage": "#c9d7f5",
    "retrieve": "#c9e8d7",
    "generate": "#f7e2b8",
    "verify": "#f5c9c9",
    "revise": "#f5dcc9",
    "handle_clarification": "#d8c9f5",
    "handle_out_of_scope": "#f5c9ea",
    "safe_failure": "#f28b82",
    "finalize": "#c9f0f5",
}

EDGE_COLOR_SOLID = "#333333"
EDGE_COLOR_TRIAGE = "#8a3ca0"
EDGE_COLOR_OK = "#1c7a3a"
EDGE_COLOR_FAIL = "#b03a2e"


def side_point(node, side):
    x, y, _ = NODES[node]
    if side == "top":
        return (x, y + H / 2)
    if side == "bottom":
        return (x, y - H / 2)
    if side == "left":
        return (x - W / 2, y)
    if side == "right":
        return (x + W / 2, y)
    raise ValueError(side)


def main():
    fig, ax = plt.subplots(figsize=(12, 13))
    ax.set_xlim(-1, 11)
    ax.set_ylim(-0.6, 13.2)
    ax.axis("off")
    ax.set_title("OrbitDesk Support Agent - LangGraph state machine", fontsize=16, fontweight="bold")

    box_style = dict(boxstyle="round,pad=0.28", linewidth=1.4)
    for key, (x, y, label) in NODES.items():
        fc = COLORS.get(key, "#eeeeee")
        ax.add_patch(mpatches.FancyBboxPatch((x - W / 2, y - H / 2), W, H, fc=fc, ec="#333333", **box_style))
        ax.text(x, y, label, ha="center", va="center", fontsize=9.6)

    def draw(p0, p1, color, style="-", curve=0.0, label=None, label_xy=None):
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops=dict(
                arrowstyle="-|>",
                linestyle=style,
                color=color,
                lw=1.6,
                connectionstyle=f"arc3,rad={curve}",
                shrinkA=3,
                shrinkB=3,
            ),
        )
        if label:
            lx, ly = label_xy if label_xy else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            ax.text(lx, ly, label, ha="center", va="center", fontsize=8.0, color="#333333",
                     bbox=dict(fc="white", ec="#bbbbbb", lw=0.5, alpha=0.9, pad=1.2))

    # ---- unconditional edges (solid, grey) ----
    draw(side_point("start", "bottom"), side_point("triage", "top"), EDGE_COLOR_SOLID)
    draw(side_point("generate", "bottom"), side_point("verify", "top"), EDGE_COLOR_SOLID)
    draw(side_point("handle_out_of_scope", "bottom"), side_point("finalize", "left"), EDGE_COLOR_SOLID, curve=-0.15)
    draw(side_point("handle_clarification", "bottom"), side_point("finalize", "right"), EDGE_COLOR_SOLID, curve=0.15)
    draw(side_point("safe_failure", "left"), side_point("finalize", "right"), EDGE_COLOR_SOLID, curve=0.2)
    draw(side_point("finalize", "bottom"), side_point("end", "top"), EDGE_COLOR_SOLID)

    # revise -> verify (loop back up), routed left of verify
    draw((1.3, 5.6 + H / 2), (5.0 - W / 2, 5.6 + 0.15), EDGE_COLOR_SOLID, curve=-0.25,
         label="revise -> verify", label_xy=(3.0, 6.35))

    # ---- conditional edges (dashed, colored) ----
    draw(side_point("triage", "left"), side_point("handle_out_of_scope", "top"), EDGE_COLOR_TRIAGE, style="--",
         curve=-0.25, label="out_of_scope", label_xy=(2.4, 10.35))
    draw(side_point("triage", "right"), side_point("handle_clarification", "top"), EDGE_COLOR_TRIAGE, style="--",
         curve=0.25, label="requires_clarification", label_xy=(7.9, 10.35))
    draw(side_point("triage", "bottom"), side_point("retrieve", "top"), EDGE_COLOR_TRIAGE, style="--",
         label="answerable /\nrequires_escalation", label_xy=(6.55, 10.1))

    draw(side_point("retrieve", "right"), side_point("handle_clarification", "left"), EDGE_COLOR_OK, style="--",
         curve=-0.3, label="low retrieval\nconfidence", label_xy=(7.6, 8.55))
    draw(side_point("retrieve", "bottom"), side_point("generate", "top"), EDGE_COLOR_OK, style="--", label="ok",
         label_xy=(5.35, 8.3))

    draw(side_point("verify", "left"), side_point("revise", "right"), EDGE_COLOR_FAIL, style="--",
         label="failed &\nrevisions left", label_xy=(3.1, 5.95))
    draw(side_point("verify", "right"), side_point("safe_failure", "top"), EDGE_COLOR_FAIL, style="--", curve=-0.25,
         label="failed & no\nrevisions left", label_xy=(7.7, 4.85))
    draw(side_point("verify", "bottom"), side_point("finalize", "top"), EDGE_COLOR_OK, style="--", label="passed",
         label_xy=(5.35, 3.7))

    legend_items = [
        mpatches.Patch(color=EDGE_COLOR_SOLID, label="unconditional edge"),
        mpatches.Patch(color=EDGE_COLOR_TRIAGE, label="conditional - triage routing"),
        mpatches.Patch(color=EDGE_COLOR_OK, label="conditional - retrieval/verify success"),
        mpatches.Patch(color=EDGE_COLOR_FAIL, label="conditional - verify failure / retry"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8.5, frameon=False, bbox_to_anchor=(-0.02, 0.0))

    ax.text(
        -0.9, 12.9,
        "Loop guard: verify -> revise is bounded by max_revisions (default 1).\n"
        "revision_count only increments each pass, so the graph is guaranteed\n"
        "to terminate (finalize) regardless of what the generator produces.",
        fontsize=8.3, va="top", ha="left",
        bbox=dict(fc="#fff8e1", ec="#c9a227", boxstyle="round,pad=0.4"),
    )

    out_path = ROOT / "diagram" / "graph.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
