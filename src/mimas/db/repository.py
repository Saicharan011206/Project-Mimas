"""Product lookup, fuzzy match, and run logging."""

import re
from uuid import UUID

from sqlalchemy import Engine, func, text
from sqlmodel import Session, SQLModel, create_engine, select

from mimas.db.models import MarketOutcome, Product, SimulationRun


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
