"""Typer + Rich CLI entrypoint."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from mimas.config import load_settings
from mimas.db.models import Product
from mimas.db.repository import (
    fetch_competitors,
    fuzzy_search_products,
    get_engine,
    init_db,
    save_market_outcome,
    save_simulation_run,
    upsert_product,
)
from mimas.engine.evaluator import SimulationResult, load_profiles, run_simulation
from mimas.schemas import ProductInput

app = typer.Typer(
    name="mimas",
    help="Project Mimas — agentic commerce simulator CLI",
)
console = Console()


class SimulationInputFile(BaseModel):
    """JSON input file contract for non-interactive simulation runs."""

    target: ProductInput
    competitors: list[ProductInput] = Field(min_length=1)


def _parse_specs_input(raw: str) -> dict[str, Any]:
    """Parse specs from JSON object string or comma-separated key=value pairs."""
    cleaned = raw.strip()
    if not cleaned:
        return {}
    if cleaned.startswith("{"):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Specs JSON must be an object.")
        return parsed

    specs: dict[str, Any] = {}
    for pair in cleaned.split(","):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        k = key.strip()
        if k:
            specs[k] = value.strip()
    return specs


def _product_from_db(product: Product) -> ProductInput:
    return ProductInput(
        brand=product.brand,
        model_name=product.model_name,
        category=product.category,
        price_inr=product.price_inr,
        specs=product.specs,
        warranty_service_notes=product.warranty_service_notes,
    )


def _prompt_product(
    session: Session | None,
    category: str,
    heading: str,
) -> ProductInput:
    """Interactively collect product details with optional Postgres fuzzy auto-fill."""
    console.print(f"\n[bold cyan]{heading}[/bold cyan]")
    prefill: Product | None = None

    if session is not None:
        search_query = typer.prompt(
            "Search catalog (brand/model) or press Enter to enter manually",
            default="",
            show_default=False,
        ).strip()
        if search_query:
            matches = fuzzy_search_products(session, search_query, category=category)
            if matches:
                for idx, item in enumerate(matches, start=1):
                    console.print(
                        f"  [{idx}] {item.brand} {item.model_name} (Rs {item.price_inr:,})"
                    )
                choice = typer.prompt(
                    "Select match number to auto-fill (or press Enter to skip)",
                    default="",
                    show_default=False,
                ).strip()
                if choice.isdigit() and 1 <= int(choice) <= len(matches):
                    prefill = matches[int(choice) - 1]
            else:
                console.print("[dim]No catalog matches found; entering manually.[/dim]")

    brand = typer.prompt("Brand", default=prefill.brand if prefill else None)
    model_name = typer.prompt(
        "Model name",
        default=prefill.model_name if prefill else None,
    )
    price_inr = typer.prompt(
        "Price (INR)",
        default=prefill.price_inr if prefill else None,
        type=int,
    )
    default_specs = (
        json.dumps(prefill.specs, ensure_ascii=False)
        if prefill and prefill.specs
        else ""
    )
    specs_raw = typer.prompt(
        "Specs (JSON object or key=val,key=val)",
        default=default_specs,
    )
    warranty_notes = typer.prompt(
        "Warranty & service notes",
        default=prefill.warranty_service_notes if prefill else "",
    )
    review_summary = typer.prompt(
        "Review summary (optional, press Enter to skip)",
        default="",
        show_default=False,
    ).strip()

    return ProductInput(
        brand=brand,
        model_name=model_name,
        category=category,
        price_inr=price_inr,
        specs=_parse_specs_input(specs_raw),
        warranty_service_notes=warranty_notes,
        review_summary=review_summary or None,
    )


def _prompt_competitors(
    session: Session | None,
    target: ProductInput,
) -> list[ProductInput]:
    """Select existing competitors in the +/-25% price bracket and/or add manually."""
    competitors: list[ProductInput] = []

    if session is not None:
        existing = fetch_competitors(
            session,
            category=target.category,
            price_inr=target.price_inr,
        )
        if existing:
            console.print(
                "\n[bold cyan]Existing competitors in +/-25% price bracket:[/bold cyan]"
            )
            for idx, item in enumerate(existing, start=1):
                console.print(
                    f"  [{idx}] {item.brand} {item.model_name} (Rs {item.price_inr:,})"
                )
            selected_raw = typer.prompt(
                "Comma-separated numbers to include (or press Enter to skip)",
                default="",
                show_default=False,
            ).strip()
            if selected_raw:
                for token in selected_raw.split(","):
                    tok = token.strip()
                    if tok.isdigit() and 1 <= int(tok) <= len(existing):
                        competitors.append(_product_from_db(existing[int(tok) - 1]))

    while not competitors or typer.confirm(
        "Add another competitor manually?",
        default=not competitors,
    ):
        competitors.append(
            _prompt_product(session, target.category, f"Competitor #{len(competitors) + 1}")
        )

    return competitors


def _render_results(result: SimulationResult) -> None:
    """Render Win Rate panel, per-profile scorecards table, and recurring signals."""
    win_pct = result.win_rate * 100.0
    summary_text = (
        f"[bold]Target:[/bold] {result.target_name}\n"
        f"[bold]Competitors:[/bold] {', '.join(result.competitor_names)}\n"
        f"[bold]Model:[/bold] {result.model_used}\n"
        f"[bold]Win Rate:[/bold] [bold green]{win_pct:.1f}%[/bold green] "
        f"({result.wins}/{result.total_profiles} profiles)\n"
        f"[bold]Average Rank:[/bold] {result.average_rank:.2f}\n"
        f"[bold]Average Score:[/bold] {result.average_target_score:.1f} / 100"
    )
    console.print(Panel(summary_text, title="Simulation Summary", border_style="cyan"))

    table = Table(title="Per-Profile Verdicts", show_lines=True)
    table.add_column("Profile", style="bold")
    table.add_column("Score (Target vs Winner)", justify="center")
    table.add_column("Rank", justify="center")
    table.add_column("Verdict")
    table.add_column("Target Deductions")
    table.add_column("Cited Memory Signals")

    for r in result.results:
        score_str = f"{r.target_score:.1f} vs {r.winner_score:.1f}"
        verdict_str = (
            "[green]WIN[/green]"
            if r.target_won
            else f"[red]LOSS -> {r.winning_product_name}[/red]"
        )
        deductions_str = (
            "; ".join(
                f"-{p.points_docked} {p.failure_bucket}" for p in r.target_penalties
            )
            or "None"
        )
        cited = (
            " | ".join(r.verdict.cited_memory_signals[:2])
            if r.verdict.cited_memory_signals
            else "—"
        )
        table.add_row(
            r.profile_label,
            score_str,
            str(r.target_rank),
            verdict_str,
            deductions_str,
            cited,
        )

    console.print(table)

    win_lines = (
        "\n".join(f"• ({count}x) {sig}" for sig, count in result.top_win_signals)
        or "• None"
    )
    loss_lines = (
        "\n".join(f"• ({count}x) {reason}" for reason, count in result.top_loss_reasons)
        or "• None"
    )
    bucket_lines = (
        ", ".join(
            f"{bucket}: {count}"
            for bucket, count in result.failure_bucket_counts.items()
        )
        or "None"
    )
    console.print(
        Panel(
            f"[bold green]Top Win Signals:[/bold green]\n{win_lines}\n\n"
            f"[bold red]Top Loss Reasons:[/bold red]\n{loss_lines}\n\n"
            f"[bold]Target Failure Buckets:[/bold] {bucket_lines}",
            title="Diagnostics",
            border_style="magenta",
        )
    )


def _persist_and_collect_feedback(
    session: Session,
    target: ProductInput,
    competitors: list[ProductInput],
    result: SimulationResult,
    *,
    interactive_feedback: bool,
) -> None:
    """Save products, simulation run, and optional anonymous market outcome."""
    target_row = upsert_product(session, target)
    competitor_rows = [upsert_product(session, comp) for comp in competitors]
    competitor_ids: list[UUID] = [row.id for row in competitor_rows]

    diagnostics = {
        "average_rank": result.average_rank,
        "average_target_score": result.average_target_score,
        "failure_bucket_counts": result.failure_bucket_counts,
        "top_win_signals": result.top_win_signals,
        "top_loss_reasons": result.top_loss_reasons,
        "profiles": [r.model_dump(mode="json") for r in result.results],
    }
    run_row = save_simulation_run(
        session,
        target_product_id=target_row.id,
        competitor_ids=competitor_ids,
        model_used=result.model_used,
        win_rate=result.win_rate,
        diagnostics=diagnostics,
    )
    console.print(f"[dim]Saved simulation run {run_row.id} to PostgreSQL.[/dim]")

    if not interactive_feedback:
        return

    sold_raw = typer.prompt(
        "Optional anonymous market outcome — actual sold price INR (Enter to skip)",
        default="",
        show_default=False,
    ).strip()
    channel_raw = typer.prompt(
        "Optional discovery channel (e.g. Amazon, Flipkart, Offline; Enter to skip)",
        default="",
        show_default=False,
    ).strip()

    if sold_raw or channel_raw:
        sold_price = int(sold_raw) if sold_raw.isdigit() else None
        save_market_outcome(
            session,
            product_id=target_row.id,
            actual_sold_price_inr=sold_price,
            discovery_channel=channel_raw or None,
        )
        console.print("[dim]Saved anonymous market outcome.[/dim]")


@app.command()
def simulate(
    input_file: Path | None = typer.Option(
        None,
        "--input-file",
        "-f",
        help="Path to JSON file containing target and competitors.",
    ),
    category: str = typer.Option(
        "smartphones",
        "--category",
        "-c",
        help="Product category (used for interactive mode and profile lookup).",
    ),
    skip_db: bool = typer.Option(
        False,
        "--skip-db",
        help="Skip PostgreSQL lookup and run persistence.",
    ),
) -> None:
    """Run an agentic commerce simulation across User-Memory profiles."""
    settings = load_settings()

    engine = None
    if not skip_db:
        try:
            engine = get_engine(settings.database_url)
            init_db(engine)
        except SQLAlchemyError as exc:
            console.print(
                f"[yellow]Warning: PostgreSQL unavailable ({exc}); continuing without DB.[/yellow]"
            )
            engine = None

    if input_file is not None:
        if not input_file.is_file():
            console.print(f"[red]Input file not found: {input_file}[/red]")
            raise typer.Exit(code=1)
        payload = SimulationInputFile.model_validate_json(
            input_file.read_text(encoding="utf-8")
        )
        target = payload.target
        competitors = payload.competitors
    else:
        if engine is not None:
            with Session(engine) as session:
                target = _prompt_product(session, category, "Target Product")
                competitors = _prompt_competitors(session, target)
        else:
            target = _prompt_product(None, category, "Target Product")
            competitors = _prompt_competitors(None, target)

    profiles = load_profiles(target.category, settings.profiles_dir)

    with console.status(
        f"[bold cyan]Running simulation across {len(profiles)} profiles...[/bold cyan]"
    ):
        result = asyncio.run(run_simulation(target, competitors, profiles, settings))

    _render_results(result)

    if engine is not None:
        with Session(engine) as session:
            _persist_and_collect_feedback(
                session,
                target,
                competitors,
                result,
                interactive_feedback=True,
            )
