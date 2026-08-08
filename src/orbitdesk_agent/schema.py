"""Pydantic mirror of data/output_schema.json.

Kept separate from the JSON Schema file so the verification node can do a
fast, typed validation without a jsonschema dependency. The two must stay in
sync; test_output_schema.py checks that.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Classification = Literal[
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
    "safe_failure",
]


class Source(BaseModel):
    source_id: str
    passage: str = Field(min_length=1)


class SupportResponse(BaseModel):
    classification: Classification
    answer: str = Field(min_length=1)
    sources: List[Source] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human: bool
    reason: str = Field(min_length=1)
    clarification_question: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")

    @field_validator("sources")
    @classmethod
    def answerable_needs_sources(cls, v, info):
        # Enforced separately in verify.py where classification is available;
        # kept lenient here so partially-built states can still be validated.
        return v
