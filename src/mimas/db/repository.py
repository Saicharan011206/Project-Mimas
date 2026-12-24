"""Product lookup, fuzzy match, and run logging."""

import re
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, func, text
from sqlmodel import Session, SQLModel, create_engine, select

from mimas.db.models import MarketOutcome, Product, ProductSource, SimulationRun
from mimas.schemas import ProductInput


def normalize_slug(brand: str, model_name: str) -> str:
    """Build a normalized lowercase slug from brand and model name."""
    raw = f"{brand} {model_name}".lower()
    return re.sub(r"[^a-z0-9]+", "-", raw).strip("-")


def get_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine for the configured database URL."""
    return create_engine(database_url)


def init_db(engine: Engine) -> None:
    """Enable pg_trgm extension and create all database tables."""
    _ = (Product, SimulationRun, MarketOutcome)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
    SQLModel.metadata.create_all(engine)


def fuzzy_search_products(
    session: Session,
    query: str,
    *,
    category: str | None = None,
    min_similarity: float = 0.2,
    limit: int = 5,
) -> list[Product]:
    """Search products by brand/model_name using pg_trgm similarity."""
    cleaned = query.strip()
    if not cleaned:
        return []

    score = func.greatest(
        func.similarity(func.concat(Product.brand, " ", Product.model_name), cleaned),
        func.similarity(Product.model_name, cleaned),
        func.similarity(Product.brand, cleaned),
    )
    stmt = select(Product).where(score >= min_similarity)
    if category is not None:
        stmt = stmt.where(Product.category == category)

    stmt = stmt.order_by(
        score.desc(),
        Product.is_verified.desc(),
        Product.created_at.desc(),
    ).limit(limit)
    return list(session.exec(stmt).all())


def fetch_competitors(
    session: Session,
    *,
    category: str,
    price_inr: int,
    exclude_product_id: UUID | None = None,
    price_tolerance: float = 0.25,
    limit: int = 10,
) -> list[Product]:
    """Fetch existing products in the same category and price bracket."""
    min_price = int(price_inr * (1.0 - price_tolerance))
    max_price = int(price_inr * (1.0 + price_tolerance))

    stmt = select(Product).where(
        Product.category == category,
        Product.price_inr >= min_price,
        Product.price_inr <= max_price,
    )
    if exclude_product_id is not None:
        stmt = stmt.where(Product.id != exclude_product_id)

    stmt = stmt.order_by(
        func.abs(Product.price_inr - price_inr).asc(),
        Product.is_verified.desc(),
    ).limit(limit)
    return list(session.exec(stmt).all())


def upsert_product(
    session: Session,
    product_input: ProductInput,
    *,
    source: ProductSource = "user_submitted",
) -> Product:
    """Insert or update a product record keyed by category and normalized_slug."""
    slug = normalize_slug(product_input.brand, product_input.model_name)
    stmt = select(Product).where(
        Product.category == product_input.category,
        Product.normalized_slug == slug,
    )
    existing = session.exec(stmt).first()
    if existing is not None:
        existing.price_inr = product_input.price_inr
        existing.specs = product_input.specs
        existing.warranty_service_notes = product_input.warranty_service_notes
        session.add(existing)
        session.commit()
        session.refresh(existing)
        return existing

    product = Product(
        category=product_input.category,
        brand=product_input.brand,
        model_name=product_input.model_name,
        normalized_slug=slug,
        price_inr=product_input.price_inr,
        specs=product_input.specs,
        warranty_service_notes=product_input.warranty_service_notes,
        source=source,
    )
    session.add(product)
    session.commit()
    session.refresh(product)
    return product


def save_simulation_run(
    session: Session,
    *,
    target_product_id: UUID,
    competitor_ids: list[UUID],
    model_used: str,
    win_rate: float,
    diagnostics: dict[str, Any],
) -> SimulationRun:
    """Persist a completed simulation run to PostgreSQL."""
    run = SimulationRun(
        target_product_id=target_product_id,
        competitor_ids=[str(cid) for cid in competitor_ids],
        model_used=model_used,
        win_rate=win_rate,
        diagnostics=diagnostics,
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def save_market_outcome(
    session: Session,
    *,
    product_id: UUID,
    actual_sold_price_inr: int | None = None,
    discovery_channel: str | None = None,
) -> MarketOutcome:
    """Persist an anonymous real-world market outcome for a product."""
    outcome = MarketOutcome(
        product_id=product_id,
        actual_sold_price_inr=actual_sold_price_inr,
        discovery_channel=discovery_channel,
    )
    session.add(outcome)
    session.commit()
    session.refresh(outcome)
    return outcome
