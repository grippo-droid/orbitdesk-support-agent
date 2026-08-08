"""Lightweight structured logging for node execution.

Each node call is recorded as one line of JSON to both stdout (via the
`logging` module) and into state["node_trace"] so the CLI / tests / video
walkthrough can show exactly which nodes ran and which conditional edge was
taken, without needing LangGraph's internal debug tooling.
"""

from __future__ import annotations

import json
import logging
import time

logger = logging.getLogger("orbitdesk_agent")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def log_node(node_name: str, extra: dict | None = None) -> str:
    entry = {"node": node_name, "ts": round(time.time(), 3)}
    if extra:
        entry.update(extra)
    logger.info(json.dumps(entry))
    return node_name
