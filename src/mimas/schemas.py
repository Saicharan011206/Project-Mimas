"""Pydantic v2 contracts."""

from typing import Any, Literal

from pydantic import BaseModel, Field

FailureBucket = Literal[
    "NONE",
    "PARSEABILITY_GAP",
    "TRUST_FRICTION",
    "VALUE_SPEC_MISS",
    "MEMORY_MISMATCH",
]


class ProductInput(BaseModel):
    """Input contract for a product under evaluation."""

    brand: str
    model_name: str
    category: str = "smartphones"
    price_inr: int = Field(gt=0)
    specs: dict[str, Any] = Field(default_factory=dict)
    warranty_service_notes: str
    review_summary: str | None = None


class UserMemoryProfile(BaseModel):
    """Structured User-Memory block used by the AI gatekeeper."""

    profile_id: str
    label: str
    market_region: str
    explicit_facts: list[str] = Field(default_factory=list)
    inferred_preferences: list[str] = Field(default_factory=list)
    episodic_snippets: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)


class EvaluationVerdict(BaseModel):
    """Reasoning-first structured verdict returned by the LLM gatekeeper."""

    tradeoff_analysis: str
    cited_memory_signals: list[str]
    winning_option_id: str
    ranked_option_ids: list[str]
    win_signals: list[str]
    failure_bucket: FailureBucket
    actionable_insight: str
