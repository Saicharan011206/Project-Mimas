"""SQLModel PostgreSQL tables."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from sqlalchemy import Column, DateTime, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel

ProductSource = Literal["user_submitted", "scraped"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Product(SQLModel, table=True):
    """Catalog product record."""

    __tablename__ = "products"

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    category: str = Field(default="smartphones", index=True)
    brand: str = Field(index=True)
    model_name: str = Field(index=True)
    normalized_slug: str = Field(index=True)
    price_inr: int
    specs: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    warranty_service_notes: str = Field(default="")
    source: ProductSource = Field(
        default="user_submitted",
        sa_column=Column(String, nullable=False),
    )
    is_verified: bool = Field(default=False)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class SimulationRun(SQLModel, table=True):
    """Logged simulation run against a target product and competitors."""

    __tablename__ = "simulation_runs"

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    target_product_id: UUID = Field(foreign_key="products.id", index=True)
    competitor_ids: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSONB, nullable=False),
    )
    model_used: str
    win_rate: float
    diagnostics: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class MarketOutcome(SQLModel, table=True):
    """Observed real-world market outcome for a product."""

    __tablename__ = "market_outcomes"

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    product_id: UUID = Field(foreign_key="products.id", index=True)
    actual_sold_price_inr: int | None = Field(default=None)
    discovery_channel: str | None = Field(default=None)
    reported_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
