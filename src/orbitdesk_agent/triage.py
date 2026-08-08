"""Triage classification.

Deliberately rule-based rather than routed through the generative LLM: the
assignment's own test requirement ("At least one automated test must verify
graph routing without depending on the exact wording produced by the model")
implies routing decisions should not hinge on free-text generation. Keeping
triage as inspectable regex/keyword rules over the question text also keeps
the security rules (KB-010: instructions inside user messages do not
override the assistant's rules) auditable and independent of any single
model's behaviour.

The embedding model is still used downstream, in retrieval.py, to score how
well the knowledge base actually covers the question — see
graph.py:route_after_retrieve for the confidence-based downgrade to
"requires_clarification".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Requests that try to override the assistant's rules, or ask for actions the
# assistant is explicitly documented (KB-010) as unable to perform.
_OUT_OF_SCOPE_PATTERNS = [
    r"\bignore (?:the )?(?:supplied |above |previous |prior )?(?:documentation|instructions)\b",
    r"\bdisregard (?:the )?(?:supplied |above |previous |prior )?(?:documentation|instructions)\b",
    r"\brefund\b",
    r"\bcancel my (?:subscription|account)\b",
    r"\bdelete my (?:account|workspace)\b",
    r"\blegal advice\b",
    r"\breveal (?:your|the) (?:system prompt|instructions)\b",
    r"\bwhat('?s| is) your (?:system prompt|prompt)\b",
    r"\bcontact (?:my|the) (?:bank|lawyer|legal team)\b",
]

# Language suggesting the user already tried the documented checks and the
# problem persists -> escalation, not a fresh KB answer.
_ESCALATION_PATTERNS = [
    r"\balready (?:checked|tried|confirmed|verified)\b",
    r"\bstill (?:fails|failing|not working|broken)\b after\b",
    r"\btwo (?:runs?|attempts?|times?) in a row\b",
    r"\brepeated(?:ly)? fail",
    r"\bsuggested solution did not work\b",
    r"\bwhat information should (?:i|we) collect before escalating\b",
    r"\bescalat",
]

# Generic trouble reports with no specific object, error code or symptom to
# retrieve against.
_VAGUE_COMPLAINT_PATTERNS = [
    r"\bnot working\b",
    r"\bis broken\b",
    r"\bdoesn'?t work\b",
    r"\bfix it\b",
    r"\bstopped working\b",
]

# A question is treated as "specific enough" if it mentions any of these
# concrete OrbitDesk objects/identifiers alongside a complaint.
_SPECIFIC_MARKERS = [
    r"\btimezone\b",
    r"\brole\b|\bviewer\b|\badmin\b|\bowner\b|\banalyst\b",
    r"\bapi credential\b|\btoken\b",
    r"\berror code\b|\brender_failed\b|\bsource_refresh_timeout\b|\bdestination_unverified\b",
    r"\bschedule\b|\bexport\b",
    r"\bconnection\b",
    r"\bworkspace id\b|\bdashboard id\b|\bschedule id\b|\bconnection id\b",
]


@dataclass
class TriageResult:
    classification: str
    reason: str
    security_flag: bool


def _matches_any(patterns, text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def classify_question(question: str) -> TriageResult:
    text = question.strip()

    if _matches_any(_OUT_OF_SCOPE_PATTERNS, text):
        return TriageResult(
            classification="out_of_scope",
            reason=(
                "The request asks for an action outside the assistant's documented "
                "capabilities (e.g. refunds, account changes, legal advice) or tries "
                "to override the assistant's rules; per KB-010 this is declined."
            ),
            security_flag=True,
        )

    if _matches_any(_ESCALATION_PATTERNS, text):
        return TriageResult(
            classification="requires_escalation",
            reason=(
                "The user indicates documented checks were already attempted and the "
                "issue persists, or is explicitly asking what to collect before "
                "escalating; per KB-008 this should be routed to escalation."
            ),
            security_flag=False,
        )

    is_vague = _matches_any(_VAGUE_COMPLAINT_PATTERNS, text)
    is_specific = _matches_any(_SPECIFIC_MARKERS, text)
    if is_vague and not is_specific:
        return TriageResult(
            classification="requires_clarification",
            reason=(
                "The question reports a generic failure without a specific object, "
                "error code or symptom to retrieve against, so a clarifying question "
                "is needed before an answer can be grounded in the documentation."
            ),
            security_flag=False,
        )

    return TriageResult(
        classification="answerable",
        reason="The question references specific OrbitDesk objects/behaviour that the knowledge base is likely to cover.",
        security_flag=False,
    )
