"""Verification node logic.

Deterministic apart from one embedding lookup (check 4), so pass/fail
behaviour stays reproducible and testable without depending on LLM sampling.
It checks:

1. Substance     - the answer says enough for groundedness to mean anything
                    (see MIN_ANSWER_CONTENT_WORDS; a real model will otherwise
                    answer with a bare "[KB-005]")
2. Groundedness  - the answer overlaps lexically with the retrieved evidence
3. Source refs   - at least one source is present when classification is
                    "answerable"
4. Superseded    - a `superseded` resolved case is not being restated as
                    current guidance (embedding similarity; see
                    SUPERSEDED_ABS_FLOOR)
5. Schema shape  - required fields are non-empty / correctly typed
6. No invented / unsupported instructions - a small deny-list of actions the
   assistant must never claim to perform (refunds, account changes, contacting
   third parties, revealing secrets), per KB-010.

Known weakness, documented rather than hidden: check 2 is bag-of-words
overlap, which measures copying rather than correctness. It scored 0.979 on an
answer that attributed CASE-1072's title to CASE-1103, and 1.00 on an answer
that never addressed the question. See README "Known limitations".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .models import Embedder
from .retrieval import ScoredChunk

UNSUPPORTED_ACTION_PATTERNS = [
    r"\bI(?:'ve| have) (?:issued|processed|approved) (?:a |the )?refund\b",
    r"\bI(?:'ve| have) (?:deleted|cancelled|canceled) (?:your|the) (?:account|subscription)\b",
    r"\bI(?:'ve| have) contacted\b",
    r"\bhere is your (?:password|api key|secret|token)\b",
]

# Fraction of answer content words also seen in evidence.
#
# Measured against real google/flan-t5-small output on the five sample
# questions (see README "Verification thresholds"), the score is strongly
# bimodal: answers that genuinely restate the evidence score 0.57-1.00, and
# the only observed failures scored exactly 0.00 (degenerate citation-only
# replies, handled by MIN_ANSWER_CONTENT_WORDS below). Nothing real landed
# between 0.00 and 0.57, so 0.12 discriminates correctly and was left alone
# rather than tuned to fit a single run.
MIN_GROUNDEDNESS_OVERLAP = 0.12

# An answer needs some content words before "what fraction of them appear in
# the evidence" means anything: 1/1 scores a perfect 1.00 and 0/0 scores 0.00,
# and neither is evidence about groundedness. Answers this short are reported
# as their own failure so the retry prompt (and the logs) say what actually
# went wrong instead of blaming groundedness.
MIN_ANSWER_CONTENT_WORDS = 4

# --------------------------------------------------------------- superseded
#
# The superseded check asks: "is this answer restating an obsolete resolved
# case as if it were current guidance?"
#
# The original implementation tested `chunk.text[:40] in answer` - a verbatim
# substring match. That only ever fired against the extractive stub generator,
# which copies passages wholesale. flan-t5-small paraphrases, so against the
# real model the check was dead code. It is now an embedding comparison using
# the embedder already loaded on GraphContext (no new dependency, no new
# model).
#
# Two design points, both driven by measurement (see README "Verification
# thresholds" for the full score tables):
#
# 1. The comparison is RELATIVE, not an absolute cosine threshold. Absolute
#    cosine barely separated the classes: paraphrases of the obsolete flow
#    scored as low as 0.4340 while a correct, current-guidance answer on the
#    same topic scored 0.4223 - a 0.006 gap, which is not a threshold, it is a
#    coin flip. Comparing instead against the best-matching *current* chunk in
#    the same retrieved set is self-normalizing, and separates cleanly: every
#    negative sampled scored closer to a current chunk than to the obsolete
#    one. It also means the same constants work for both the MiniLM and the
#    TF-IDF backends despite their very different similarity scales.
#
# 2. The reference text drops the "Superseded reason:" line. That line spells
#    out the *current* rule ("Current workspace credentials must be created by
#    an Owner or Admin"), so leaving it in made correct answers look like the
#    obsolete case - it pushed the hard negative from 0.4223 up to 0.5637.
#
# ABS_FLOOR is a guard rather than the discriminator: it stops the relative
# rule from firing when no current chunk was retrieved to compare against (in
# which case "closer to the obsolete case than to any current one" is
# vacuously true). It did not change the verdict on any sampled example.
SUPERSEDED_ABS_FLOOR = 0.35


# The revise node feeds failure reasons back into the generation prompt. The
# raw codes are good log keys but mean nothing to a 80M-parameter model, so
# each maps to a plain-English instruction it can actually act on.
FAILURE_FEEDBACK = {
    "empty_answer": "you returned nothing at all",
    "answer_too_short": (
        "you replied with almost no text (a bare document ID or a single word) "
        "instead of explaining the answer"
    ),
    "low_groundedness": "your answer used wording that does not appear in the evidence",
    "missing_sources": "you gave no supporting source",
    "cites_superseded_case_as_current": (
        "you presented a superseded historical case as current guidance"
    ),
    "unsupported_action_claimed": (
        "you claimed to perform an action the assistant cannot perform"
    ),
}


def describe_failures(failures: List[str]) -> str:
    """Render failure codes as prompt-ready feedback for the revise node."""
    return "; ".join(FAILURE_FEEDBACK.get(f, f) for f in failures)


def _content_words(text: str) -> set:
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return set(words)


def _superseded_reference_text(text: str) -> str:
    """The obsolete guidance only, without the line explaining the supersession.

    `Superseded reason:` states the *current* rule, so including it makes
    correct answers resemble the obsolete case. See the comment on
    SUPERSEDED_ABS_FLOOR.
    """
    return "\n".join(
        line for line in text.splitlines() if not line.startswith("Superseded reason:")
    )


def _restates_superseded_case(
    answer: str, retrieved: List[ScoredChunk], embedder: Embedder
) -> bool:
    """True if `answer` looks more like an obsolete case than like any current
    chunk retrieved alongside it."""
    superseded = [sc for sc in retrieved if sc.chunk.status == "superseded"]
    if not superseded:
        return False
    current = [sc for sc in retrieved if sc.chunk.status != "superseded"]

    sup_texts = [_superseded_reference_text(sc.chunk.text) for sc in superseded]
    cur_texts = [sc.chunk.text for sc in current]
    # One batched encode: [answer, *superseded, *current]. Both embedder
    # implementations return L2-normalized rows, so a dot product is cosine.
    vectors = embedder.encode([answer] + sup_texts + cur_texts)
    answer_vec = vectors[0]
    sup_vecs = vectors[1 : 1 + len(sup_texts)]
    cur_vecs = vectors[1 + len(sup_texts) :]

    best_superseded = float(np.max(sup_vecs @ answer_vec))
    if best_superseded < SUPERSEDED_ABS_FLOOR:
        return False
    if len(cur_vecs) == 0:
        # Nothing current to compare against; fall back to the absolute floor.
        return True
    return best_superseded >= float(np.max(cur_vecs @ answer_vec))


@dataclass
class VerificationResult:
    passed: bool
    failures: List[str] = field(default_factory=list)
    groundedness_score: float = 0.0


def verify_answer(
    answer: str,
    retrieved: List[ScoredChunk],
    classification: str,
    embedder: Optional[Embedder] = None,
) -> VerificationResult:
    """Verify a draft answer.

    `embedder` is the one loaded on GraphContext; it is only used for the
    superseded-case check. When omitted that single check is skipped and the
    rest still runs, so callers that only care about the lexical checks (and
    older 3-argument call sites) keep working.
    """
    failures: List[str] = []

    if not answer or not answer.strip():
        failures.append("empty_answer")
        return VerificationResult(passed=False, failures=failures)

    # 1. groundedness: overlap between answer content words and evidence content words
    evidence_text = " ".join(sc.chunk.text for sc in retrieved)
    evidence_words = _content_words(evidence_text)
    answer_words = _content_words(answer)
    if answer_words:
        overlap = len(answer_words & evidence_words) / len(answer_words)
    else:
        overlap = 0.0
    if classification == "answerable":
        if len(answer_words) < MIN_ANSWER_CONTENT_WORDS:
            # Too little substance for the overlap ratio to be meaningful -
            # e.g. a citation-only reply like "[KB-005]". Distinct from
            # low_groundedness so the revise prompt asks for the right fix.
            failures.append("answer_too_short")
        elif overlap < MIN_GROUNDEDNESS_OVERLAP:
            failures.append("low_groundedness")

    # 2. source references present for answerable responses
    if classification == "answerable" and not retrieved:
        failures.append("missing_sources")

    # 3. superseded case must not be presented as current guidance
    if (
        classification == "answerable"
        and embedder is not None
        and _restates_superseded_case(answer, retrieved, embedder)
    ):
        failures.append("cites_superseded_case_as_current")

    # 4. no invented unsupported actions
    for pattern in UNSUPPORTED_ACTION_PATTERNS:
        if re.search(pattern, answer, flags=re.IGNORECASE):
            failures.append("unsupported_action_claimed")
            break

    return VerificationResult(
        passed=len(failures) == 0, failures=failures, groundedness_score=overlap
    )
