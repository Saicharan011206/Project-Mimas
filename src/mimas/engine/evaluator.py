"""Async LLM runner with option shuffling."""

import asyncio
import random
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from mimas.config import Settings
from mimas.engine.prompts import (
    build_system_prompt,
    build_user_prompt,
    option_id_for_index,
)
from mimas.schemas import EvaluationVerdict, ProductInput, UserMemoryProfile


class ProfileEvaluationResult(BaseModel):
    """Mapped outcome for a single User-Memory profile evaluation."""

    profile_id: str
    profile_label: str
    target_option_id: str
    option_map: dict[str, str]
    winning_product_name: str
    ranked_product_names: list[str]
    target_rank: int
    target_won: bool
    verdict: EvaluationVerdict


class SimulationResult(BaseModel):
    """Aggregated simulation outcome computed strictly in Python."""

    target_name: str
    competitor_names: list[str]
    model_used: str
    total_profiles: int
    wins: int
    win_rate: float
    average_rank: float
    failure_bucket_counts: dict[str, int]
    top_win_signals: list[tuple[str, int]]
    top_loss_reasons: list[tuple[str, int]]
    results: list[ProfileEvaluationResult]


def _product_label(product: ProductInput) -> str:
    return f"{product.brand} {product.model_name}".strip()


def load_profiles(category: str, profiles_dir: Path) -> list[UserMemoryProfile]:
    """Load all UserMemoryProfile JSON files for a product category."""
    category_dir = profiles_dir / category
    if not category_dir.is_dir():
        raise FileNotFoundError(f"Profiles directory not found: {category_dir}")

    files = sorted(category_dir.glob("*.json"))
    if not files:
        raise ValueError(f"No profile JSON files found in: {category_dir}")

    return [
        UserMemoryProfile.model_validate_json(path.read_text(encoding="utf-8"))
        for path in files
    ]


def _normalize_option_id(raw: str, valid_ids: set[str]) -> str:
    cleaned = raw.strip()
    if cleaned in valid_ids:
        return cleaned
    lowered = cleaned.lower()
    for option_id in valid_ids:
        if option_id.lower() == lowered:
            return option_id
        letter = option_id.removeprefix("Option ").lower()
        if lowered == letter:
            return option_id
    return cleaned


async def _evaluate_profile(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    profile: UserMemoryProfile,
    target: ProductInput,
    competitors: list[ProductInput],
    settings: Settings,
    rng: random.Random,
) -> ProfileEvaluationResult:
    candidates: list[tuple[bool, ProductInput]] = [(True, target)] + [
        (False, comp) for comp in competitors
    ]
    rng.shuffle(candidates)

    blinded_options: list[tuple[str, ProductInput]] = []
    option_map: dict[str, str] = {}
    target_option_id = ""
    for idx, (is_target, product) in enumerate(candidates):
        option_id = option_id_for_index(idx)
        blinded_options.append((option_id, product))
        option_map[option_id] = _product_label(product)
        if is_target:
            target_option_id = option_id

    system_prompt = build_system_prompt(profile)
    user_prompt = build_user_prompt(blinded_options)

    async with semaphore:
        response = await client.beta.chat.completions.parse(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=EvaluationVerdict,
        )

    verdict = response.choices[0].message.parsed
    if verdict is None:
        raise RuntimeError(
            f"Model returned an unparseable verdict for profile '{profile.profile_id}'."
        )

    valid_ids = set(option_map.keys())
    winning_id = _normalize_option_id(verdict.winning_option_id, valid_ids)
    ranked_ids = [
        _normalize_option_id(oid, valid_ids) for oid in verdict.ranked_option_ids
    ]

    if target_option_id in ranked_ids:
        target_rank = ranked_ids.index(target_option_id) + 1
    elif winning_id == target_option_id:
        target_rank = 1
    else:
        target_rank = len(candidates)

    target_won = winning_id == target_option_id
    winning_product_name = option_map.get(winning_id, winning_id)
    ranked_product_names = [option_map.get(oid, oid) for oid in ranked_ids]

    return ProfileEvaluationResult(
        profile_id=profile.profile_id,
        profile_label=profile.label,
        target_option_id=target_option_id,
        option_map=option_map,
        winning_product_name=winning_product_name,
        ranked_product_names=ranked_product_names,
        target_rank=target_rank,
        target_won=target_won,
        verdict=verdict,
    )


async def run_simulation(
    target: ProductInput,
    competitors: list[ProductInput],
    profiles: list[UserMemoryProfile],
    settings: Settings,
    *,
    max_concurrency: int = 4,
    seed: int | None = None,
) -> SimulationResult:
    """Run blinded, shuffled product evaluations across all profiles in parallel."""
    if not settings.llm_api_key.strip():
        raise ValueError("LLM_API_KEY is not configured. Set it in your environment or .env.")
    if not competitors:
        raise ValueError("At least one competitor product is required.")
    if not profiles:
        raise ValueError("At least one UserMemoryProfile is required.")

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    semaphore = asyncio.Semaphore(max_concurrency)
    base_rng = random.Random(seed)

    tasks = [
        _evaluate_profile(
            client=client,
            semaphore=semaphore,
            profile=profile,
            target=target,
            competitors=competitors,
            settings=settings,
            rng=random.Random(base_rng.randint(0, 2**32 - 1)),
        )
        for profile in profiles
    ]
    results = list(await asyncio.gather(*tasks))

    total_profiles = len(results)
    wins = sum(1 for r in results if r.target_won)
    win_rate = wins / total_profiles
    average_rank = sum(r.target_rank for r in results) / total_profiles

    bucket_counter = Counter(r.verdict.failure_bucket for r in results)
    win_signal_counter: Counter[str] = Counter()
    loss_reason_counter: Counter[str] = Counter()

    for r in results:
        if r.target_won:
            for signal in r.verdict.win_signals:
                cleaned = signal.strip()
                if cleaned:
                    win_signal_counter[cleaned] += 1
        else:
            reason = r.verdict.actionable_insight.strip() or r.verdict.failure_bucket
            loss_reason_counter[reason] += 1

    return SimulationResult(
        target_name=_product_label(target),
        competitor_names=[_product_label(c) for c in competitors],
        model_used=settings.llm_model,
        total_profiles=total_profiles,
        wins=wins,
        win_rate=win_rate,
        average_rank=average_rank,
        failure_bucket_counts=dict(bucket_counter),
        top_win_signals=win_signal_counter.most_common(5),
        top_loss_reasons=loss_reason_counter.most_common(5),
        results=results,
    )
