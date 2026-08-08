"""Shared typed state passed between every node in the graph.

Using a single TypedDict keeps the graph's contract explicit: every node
reads a subset of these fields and writes back only the fields it owns.
LangGraph merges each node's returned dict into this state.
"""

from __future__ import annotations

from typing import List, Optional, TypedDict


class RetrievedPassage(TypedDict):
    source_id: str          # e.g. "KB-004" or "CASE-1103"
    source_type: str        # "knowledge_base" | "resolved_case"
    title: str
    passage: str             # the retrieved excerpt
    score: float             # cosine similarity, 0-1
    status: str               # "current" | "superseded" | "escalated" | "resolved"


class AgentState(TypedDict, total=False):
    # ---- input -----------------------------------------------------
    question_id: str
    question: str

    # ---- triage ------------------------------------------------------
    classification: str          # answerable | requires_clarification |
                                  # requires_escalation | out_of_scope | safe_failure
    triage_reason: str
    security_flag: bool          # True if question looks like a prompt-injection /
                                  # out-of-policy action request (KB-010)

    # ---- retrieval -----------------------------------------------------
    retrieved: List[RetrievedPassage]
    retrieval_confidence: float

    # ---- generation ------------------------------------------------------
    draft_answer: str
    clarification_question: Optional[str]

    # ---- verification -----------------------------------------------------
    verification_passed: bool
    verification_failures: List[str]
    revision_count: int
    max_revisions: int

    # ---- output ------------------------------------------------------
    final_answer: str
    sources: List[dict]
    confidence: float
    requires_human: bool
    reason: str
    warnings: List[str]

    # ---- observability -----------------------------------------------------
    node_trace: List[str]
