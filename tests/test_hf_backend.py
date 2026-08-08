"""Regression tests that run against the REAL local Hugging Face models.

Why this file exists
--------------------
`test_graph_routing.py` deliberately runs on the deterministic stub backend so
routing is testable in milliseconds. That is the right trade-off for routing,
but it left a real gap: the stub generator is extractive, so it always
produces long, evidence-heavy text and *always* satisfies the groundedness
check. The whole suite passed while the `hf` backend was answering two of the
five sample questions with a bare citation ("[KB-003]", "[KB-005]") and
falling through to `safe_failure`. Nothing that only exercises the stub can
catch that class of bug.

These tests therefore assert the *shape* of real model output - that an
answerable question yields an answer with enough substance to verify, and
routes to `finalize` rather than `safe_failure`. They still do not assert
exact wording, per the assignment's "must not depend on the exact wording
produced by the model" requirement.

They are skipped automatically when the model weights are not already in the
local Hugging Face cache, so a clean checkout without the ~400MB download (or
a network-restricted CI runner) still gets a green suite. Populate the cache
with any `--backend hf` run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbitdesk_agent.models import (  # noqa: E402
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
)
from orbitdesk_agent.schema import SupportResponse  # noqa: E402
from orbitdesk_agent.verify import MIN_ANSWER_CONTENT_WORDS, _content_words  # noqa: E402

DATA_DIR = Path(__file__).parent.parent / "data"


def _cached(repo_id: str) -> bool:
    """True if the model is already in the local HF cache (no network hit)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover - huggingface_hub ships with transformers
        return False
    return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)


models_cached = pytest.mark.skipif(
    not (_cached(EMBEDDING_MODEL_NAME) and _cached(GENERATION_MODEL_NAME)),
    reason=(
        "local HF model weights not cached; run "
        "`python cli.py --backend hf --all` once to populate the cache"
    ),
)


@pytest.fixture(scope="module")
def hf_ctx():
    """Loads the real models once for the whole module (~25s cold)."""
    from orbitdesk_agent.graph import GraphContext

    return GraphContext(DATA_DIR, backend="hf")


@pytest.fixture(scope="module")
def hf_app(hf_ctx):
    from orbitdesk_agent.graph import build_graph

    return build_graph(hf_ctx, max_revisions=1)


def _invoke(app, question, question_id):
    return app.invoke({"question_id": question_id, "question": question, "node_trace": []})


@models_cached
@pytest.mark.parametrize(
    "question_id,question",
    [
        (
            "Q-001",
            "Our daily dashboard exports stopped appearing at the expected time after "
            "an Admin changed the workspace timezone yesterday. The schedule still "
            "looks active. What should we check, and can the missed export be recovered?",
        ),
        ("Q-002", "I am a read-only Viewer. Can I create an API credential for a reporting script?"),
    ],
)
def test_answerable_questions_are_answered_not_safe_failed(hf_app, question_id, question):
    """The regression this file was written for.

    Before the generation prompt was fixed, flan-t5-small replied to both of
    these with just the bracketed source ID, which has no content words, so
    verification rejected it and the graph degraded to safe_failure.
    """
    result = _invoke(hf_app, question, question_id)

    assert result["classification"] == "answerable", (
        f"{question_id} degraded to {result['classification']!r}; "
        f"answer was {result['final_answer']!r}"
    )
    assert "safe_failure" not in result["node_trace"]
    assert result["node_trace"][-1] == "finalize"
    assert result["sources"], "answerable responses must cite at least one source"


@models_cached
def test_generated_answer_has_enough_substance_to_verify(hf_app):
    """A citation-only answer ('[KB-005]') has zero content words. Assert the
    real model produces something verification can actually score, without
    asserting any particular wording."""
    result = _invoke(
        hf_app,
        "I am a read-only Viewer. Can I create an API credential for a reporting script?",
        "HF-SUBSTANCE",
    )
    content = _content_words(result["final_answer"])
    assert len(content) >= MIN_ANSWER_CONTENT_WORDS, (
        f"answer has only {len(content)} content words: {result['final_answer']!r}"
    )


@models_cached
def test_real_model_output_is_schema_valid(hf_app):
    result = _invoke(
        hf_app,
        "We already checked the dashboard, connections and destination. Two export "
        "runs in a row failed with render_failed. What should we do next, and what "
        "information is safe to send?",
        "HF-SCHEMA",
    )
    SupportResponse(
        classification=result["classification"],
        answer=result["final_answer"],
        sources=result["sources"],
        confidence=result["confidence"],
        requires_human=result["requires_human"],
        reason=result["reason"],
        clarification_question=result.get("clarification_question"),
        warnings=result.get("warnings", []),
    )


@models_cached
def test_superseded_check_works_with_the_real_embedder(hf_ctx):
    """The stub backend's TF-IDF embedder separates this case easily; MiniLM
    is the harder and the production-relevant case, so assert it there too.

    Measured margins for these two answers on MiniLM are +0.1825 (paraphrase)
    and -0.1869 (current guidance) - see README "Verification thresholds".
    """
    from orbitdesk_agent.graph import TOP_K
    from orbitdesk_agent.verify import verify_answer

    scored = hf_ctx.retriever.search(
        "Can an Analyst create a personal API token for their own script?", top_k=TOP_K
    )
    assert any(sc.chunk.status == "superseded" for sc in scored)

    paraphrase = (
        "Analysts who need API access for their own script should create a "
        "personal token from their profile."
    )
    current = (
        "Only an Owner or Admin can create a workspace API credential, from "
        "Settings > Developer > API credentials. Analysts and Viewers cannot "
        "create API credentials."
    )

    flagged = verify_answer(paraphrase, scored, "answerable", embedder=hf_ctx.embedder)
    assert "cites_superseded_case_as_current" in flagged.failures

    clean = verify_answer(current, scored, "answerable", embedder=hf_ctx.embedder)
    assert "cites_superseded_case_as_current" not in clean.failures


@models_cached
def test_reported_revisions_are_resolved_commit_hashes():
    """README quotes exact revisions; make sure they are real hashes and not
    the 'unresolved' fallback."""
    from orbitdesk_agent.models import build_embedder, build_generator

    for handle in (build_embedder("hf"), build_generator("hf")):
        rev = getattr(handle, "revision", None)
        assert rev and rev != "unresolved", f"{handle.model_name} revision unresolved"
        assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), rev
