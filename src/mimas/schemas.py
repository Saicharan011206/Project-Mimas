"""Pydantic v2 contracts."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

FailureBucket = Literal[
    "PARSEABILITY_GAP",
    "TRUST_FRICTION",
    "VALUE_SPEC_MISS",
    "MEMORY_MISMATCH",
]


class ScoringWeights(BaseModel):
    """Pillar weights (0-100) for a profile; must sum to 100."""

    brand_status_ecosystem: int = Field(ge=0, le=100)
    specs_performance: int = Field(ge=0, le=100)
    trust_service_longevity: int = Field(ge=0, le=100)
    price_emi_value: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _validate_total(self) -> "ScoringWeights":
        total = (
            self.brand_status_ecosystem
            + self.specs_performance
            + self.trust_service_longevity
            + self.price_emi_value
        )
        if total != 100:
            raise ValueError(f"ScoringWeights must sum to 100, got {total}.")
        return self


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
    scoring_weights: ScoringWeights
    explicit_facts: list[str] = Field(default_factory=list)
    inferred_preferences: list[str] = Field(default_factory=list)
    episodic_snippets: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)


class PenaltyItem(BaseModel):
    """Itemized penalty docked from an option's weighted score."""

    reason: str
    failure_bucket: FailureBucket
    points_docked: int = Field(ge=1, le=25)


class OptionScorecard(BaseModel):
    """Per-option pillar scores (0.0-10.0) and itemized penalties."""

    option_id: str
    brand_status_ecosystem: float = Field(ge=0.0, le=10.0)
    specs_performance: float = Field(ge=0.0, le=10.0)
    trust_service_longevity: float = Field(ge=0.0, le=10.0)
    price_emi_value: float = Field(ge=0.0, le=10.0)
    penalties: list[PenaltyItem] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)


class EvaluationVerdict(BaseModel):
    """Reasoning-first structured verdict returned by the LLM gatekeeper."""

    tradeoff_analysis: str
    cited_memory_signals: list[str]
    option_scorecards: list[OptionScorecard]
    actionable_insight: str
