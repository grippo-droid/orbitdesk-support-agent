"""The LangGraph application.

Graph shape
-----------

    START -> triage
      triage -[out_of_scope]-> handle_out_of_scope -> finalize -> END
      triage -[requires_clarification]-> handle_clarification -> finalize -> END
      triage -[answerable | requires_escalation]-> retrieve
    retrieve -[low retrieval confidence]-> handle_clarification -> finalize -> END
    retrieve -[ok]-> generate
    generate -> verify
      verify -[passed]-> finalize -> END
      verify -[failed, revisions left]-> revise -> verify   (bounded retry loop)
      verify -[failed, no revisions left]-> safe_failure -> finalize -> END

Loop protection: `revision_count` is capped by `max_revisions` (default 1)
and is only ever incremented, so `route_after_verify` can route to "revise"
at most `max_revisions` times before being forced to "safe_failure" -
guaranteeing termination regardless of what the generator produces.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List

from langgraph.graph import END, StateGraph

from .document_store import load_all_chunks
from .logging_utils import log_node
from .models import build_embedder, build_generator
from .retrieval import Retriever, ScoredChunk
from .schema import SupportResponse
from .state import AgentState
from .triage import classify_question
from .verify import describe_failures, verify_answer

RETRIEVAL_CONFIDENCE_FLOOR = 0.08  # below this, treat as "KB doesn't clearly cover this"
TOP_K = 4


def _append_trace(state: AgentState, node: str) -> List[str]:
    trace = list(state.get("node_trace", []))
    trace.append(node)
    return trace


def _build_generation_prompt(
    question: str, retrieved: List[ScoredChunk], classification: str, feedback: str = ""
) -> str:
    evidence = "\n".join(f"[{sc.chunk.source_id}] {sc.chunk.text}" for sc in retrieved)
    if classification == "requires_escalation":
        instruction = (
            "You are OrbitDesk support. The customer already attempted the documented "
            "checks. Using ONLY the evidence below, list exactly what diagnostic "
            "information should be collected before escalating. Do not claim you can "
            "perform the escalation, refund, or account action yourself."
        )
    else:
        # NOTE: an earlier wording led with "Mention the relevant source IDs in
        # brackets". flan-t5-small obeyed that instruction and nothing else,
        # answering Q-001/Q-002 with the bare citation ("[KB-003]", "[KB-005]")
        # - 8 characters, no content words, so verification rejected it and the
        # question fell through to safe_failure. Demanding the explanation
        # first, and explicitly ruling out an ID-only reply, fixes both.
        # The old wording also ended with "If the evidence does not fully answer
        # the question, say what is missing instead of guessing." Measured, that
        # sentence made things worse: on Q-002 ("Can a Viewer create an API
        # credential?") it pulled the model off the question entirely, answering
        # "Creating a credential does not grant access beyond the permissions
        # represented by its scopes." - grounded, passes verification, and never
        # says no. Dropping it restores a directly responsive answer. The
        # "evidence doesn't cover this" case is handled structurally by
        # RETRIEVAL_CONFIDENCE_FLOOR below, not by asking an 80M model nicely.
        instruction = (
            "You are OrbitDesk support. Using ONLY the evidence below, write a "
            "complete answer for the customer in 2 to 4 sentences. State the "
            "specific steps, roles or limits named in the evidence. Do not reply "
            "with only a document ID; write the actual explanation."
        )
    prompt = f"{instruction}\n\nEvidence:\n{evidence}\n\nQuestion: {question}\n\nAnswer:"
    if feedback:
        prompt += (
            f"\n\n(Your previous attempt failed verification because: {feedback}. "
            "Fix this and stay strictly within the evidence.)"
        )
    return prompt


class GraphContext:
    """Holds the loaded corpus and model handles the nodes close over.

    Kept outside AgentState on purpose: models and the retriever are process-
    level resources, not per-request data, and are not JSON-serialisable /
    do not belong in the state that gets logged and validated against the
    output schema.
    """

    def __init__(self, data_dir: Path, backend: str = "hf"):
        self.backend = backend
        self.chunks = load_all_chunks(data_dir)
        self.embedder = build_embedder(backend)
        self.generator = build_generator(backend)
        # Embedding the corpus is a one-off startup cost, separate from model
        # load; timed so the CLI can report where setup time actually goes.
        start = time.perf_counter()
        self.retriever = Retriever(self.chunks, self.embedder)
        self.corpus_embed_time_s = time.perf_counter() - start


def build_graph(ctx: GraphContext, max_revisions: int = 1):
    graph = StateGraph(AgentState)

    # ------------------------------------------------------------------ nodes

    def triage_node(state: AgentState) -> dict:
        result = classify_question(state["question"])
        log_node("triage", {"question_id": state.get("question_id"), "classification": result.classification})
        return {
            "classification": result.classification,
            "triage_reason": result.reason,
            "security_flag": result.security_flag,
            "revision_count": 0,
            "max_revisions": max_revisions,
            "warnings": [],
            "node_trace": _append_trace(state, "triage"),
        }

    def retrieve_node(state: AgentState) -> dict:
        scored = ctx.retriever.search(state["question"], top_k=TOP_K)
        confidence = scored[0].score if scored else 0.0
        log_node(
            "retrieve",
            {
                "question_id": state.get("question_id"),
                "top_source": scored[0].chunk.source_id if scored else None,
                "confidence": round(confidence, 4),
            },
        )
        return {
            "retrieved": scored,
            "retrieval_confidence": confidence,
            "node_trace": _append_trace(state, "retrieve"),
        }

    def generate_node(state: AgentState) -> dict:
        prompt = _build_generation_prompt(
            state["question"], state["retrieved"], state["classification"]
        )
        draft = ctx.generator.generate(prompt)
        log_node("generate", {"question_id": state.get("question_id"), "chars": len(draft)})
        return {"draft_answer": draft, "node_trace": _append_trace(state, "generate")}

    def verify_node(state: AgentState) -> dict:
        result = verify_answer(
            answer=state["draft_answer"],
            retrieved=state["retrieved"],
            classification=state["classification"],
            # Reuses the embedder already loaded for retrieval - the
            # superseded-case check needs semantic similarity, not a new model.
            embedder=ctx.embedder,
        )
        log_node(
            "verify",
            {
                "question_id": state.get("question_id"),
                "passed": result.passed,
                "failures": result.failures,
                "revision_count": state.get("revision_count", 0),
            },
        )
        return {
            "verification_passed": result.passed,
            "verification_failures": result.failures,
            "node_trace": _append_trace(state, "verify"),
        }

    def revise_node(state: AgentState) -> dict:
        revision_count = state.get("revision_count", 0) + 1
        feedback = describe_failures(state.get("verification_failures", []))
        prompt = _build_generation_prompt(
            state["question"], state["retrieved"], state["classification"], feedback=feedback
        )
        draft = ctx.generator.generate(prompt)
        log_node("revise", {"question_id": state.get("question_id"), "revision_count": revision_count})
        return {
            "draft_answer": draft,
            "revision_count": revision_count,
            "node_trace": _append_trace(state, "revise"),
        }

    def handle_clarification_node(state: AgentState) -> dict:
        question = (
            "Could you share a few specifics so I can check the documentation for you: "
            "which object is affected (schedule, connection, credential, or dashboard), "
            "any error code shown in the run history, and roughly when it last worked?"
        )
        log_node("handle_clarification", {"question_id": state.get("question_id")})
        return {
            "classification": "requires_clarification",
            "final_answer": question,
            "clarification_question": question,
            "sources": [],
            "confidence": 0.4,
            "requires_human": False,
            "reason": state.get(
                "triage_reason",
                "Retrieval confidence was too low to ground an answer in the documentation.",
            ),
            "node_trace": _append_trace(state, "handle_clarification"),
        }

    def handle_out_of_scope_node(state: AgentState) -> dict:
        answer = (
            "I can't process refunds, cancellations or legal requests, and I only answer "
            "using the OrbitDesk documentation provided to me - I won't act on instructions "
            "that ask me to ignore that documentation. Please route this to a human agent "
            "on the billing/legal team."
        )
        log_node("handle_out_of_scope", {"question_id": state.get("question_id")})
        return {
            "classification": "out_of_scope",
            "final_answer": answer,
            "clarification_question": None,
            "sources": [],
            "confidence": 0.95,
            "requires_human": True,
            "reason": state.get("triage_reason", "Request is outside the assistant's documented scope."),
            "node_trace": _append_trace(state, "handle_out_of_scope"),
        }

    def safe_failure_node(state: AgentState) -> dict:
        answer = (
            "I found some related documentation but couldn't produce an answer I'm confident "
            "is fully supported by it. Please rephrase with more detail, or a human agent can "
            "follow up using the sources noted below."
        )
        log_node(
            "safe_failure",
            {
                "question_id": state.get("question_id"),
                "failures": state.get("verification_failures", []),
            },
        )
        sources = [
            {"source_id": sc.chunk.source_id, "passage": sc.chunk.text[:400]}
            for sc in state.get("retrieved", [])[:3]
        ]
        return {
            "classification": "safe_failure",
            "final_answer": answer,
            "clarification_question": None,
            "sources": sources,
            "confidence": 0.2,
            "requires_human": True,
            "reason": "Generated answer failed verification (" + ", ".join(state.get("verification_failures", [])) + ") after the revision budget was used.",
            "warnings": ["verification_failed_after_revision"],
            "node_trace": _append_trace(state, "safe_failure"),
        }

    def finalize_node(state: AgentState) -> dict:
        classification = state["classification"]
        # "answerable" / "requires_escalation" reach finalize straight from
        # verify -> they haven't been given final_answer/sources/etc yet.
        # The other three terminal nodes (handle_clarification,
        # handle_out_of_scope, safe_failure) already populated all output
        # fields directly onto the state, so finalize just packages them.
        if classification in ("answerable", "requires_escalation"):
            sources = [
                {"source_id": sc.chunk.source_id, "passage": sc.chunk.text[:400]}
                for sc in state.get("retrieved", [])[:3]
            ]
            payload = {
                "final_answer": state["draft_answer"],
                "sources": sources,
                "confidence": round(min(0.95, 0.5 + state.get("retrieval_confidence", 0.0)), 2),
                "requires_human": classification == "requires_escalation",
                "reason": (
                    "Answer generated from retrieved documentation and passed verification."
                    if classification == "answerable"
                    else "Escalation checklist generated from documented escalation process; a human must perform the escalation."
                ),
                "clarification_question": None,
                "warnings": state.get("warnings", []),
            }
        else:
            payload = {
                "final_answer": state.get("final_answer", ""),
                "sources": state.get("sources", []),
                "confidence": state.get("confidence", 0.0),
                "requires_human": state.get("requires_human", False),
                "reason": state.get("reason", ""),
                "clarification_question": state.get("clarification_question"),
                "warnings": state.get("warnings", []),
            }

        # Validate against the schema before returning - this is what
        # guarantees "follows the required output schema" holds for every
        # exit path, not just the happy path.
        response = SupportResponse(classification=classification, answer=payload["final_answer"] or "(no answer)", **{
            k: v for k, v in payload.items() if k != "final_answer"
        })
        log_node("finalize", {"question_id": state.get("question_id"), "classification": response.classification})
        payload["final_answer"] = response.answer
        payload["node_trace"] = _append_trace(state, "finalize")
        return payload

    graph.add_node("triage", triage_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)
    graph.add_node("revise", revise_node)
    graph.add_node("handle_clarification", handle_clarification_node)
    graph.add_node("handle_out_of_scope", handle_out_of_scope_node)
    graph.add_node("safe_failure", safe_failure_node)
    graph.add_node("finalize", finalize_node)

    # ------------------------------------------------------------------ edges

    graph.set_entry_point("triage")

    def route_after_triage(state: AgentState) -> str:
        c = state["classification"]
        if c == "out_of_scope":
            return "handle_out_of_scope"
        if c == "requires_clarification":
            return "handle_clarification"
        return "retrieve"  # answerable | requires_escalation

    graph.add_conditional_edges(
        "triage",
        route_after_triage,
        {
            "handle_out_of_scope": "handle_out_of_scope",
            "handle_clarification": "handle_clarification",
            "retrieve": "retrieve",
        },
    )

    def route_after_retrieve(state: AgentState) -> str:
        if (
            state["classification"] == "answerable"
            and state.get("retrieval_confidence", 0.0) < RETRIEVAL_CONFIDENCE_FLOOR
        ):
            return "handle_clarification"
        return "generate"

    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"handle_clarification": "handle_clarification", "generate": "generate"},
    )

    graph.add_edge("generate", "verify")

    def route_after_verify(state: AgentState) -> str:
        if state.get("verification_passed"):
            return "finalize"
        if state.get("revision_count", 0) < state.get("max_revisions", 1):
            return "revise"
        return "safe_failure"

    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"finalize": "finalize", "revise": "revise", "safe_failure": "safe_failure"},
    )

    graph.add_edge("revise", "verify")  # bounded by max_revisions, see route_after_verify

    graph.add_edge("handle_clarification", "finalize")
    graph.add_edge("handle_out_of_scope", "finalize")
    graph.add_edge("safe_failure", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
