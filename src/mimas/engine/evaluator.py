"""Async LLM runner with option shuffling and Python-computed scoring."""

import asyncio
import random
import re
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
from mimas.schemas import (
    EvaluationVerdict,
    OptionScorecard,
    PenaltyItem,
    ProductInput,
    ScoringWeights,
    UserMemoryProfile,
)


class ComputedOptionScore(BaseModel):
    """Python-computed weighted score and de-anonymized scorecard for one option."""

    option_id: str
    product_name: str
    is_target: bool
    weighted_base_score: float
    total_penalties: int
    final_score: float
    pillar_scores: dict[str, float]
    penalties: list[PenaltyItem]
    strengths: list[str]


class ProfileEvaluationResult(BaseModel):
    """Mapped and scored outcome for a single User-Memory profile evaluation."""

    profile_id: str
    profile_label: str
    target_option_id: str
    option_map: dict[str, str]
    ranked_options: list[ComputedOptionScore]
    winning_product_name: str
    target_score: float
    winner_score: float
    target_rank: int
    target_won: bool
    target_penalties: list[PenaltyItem]
    target_strengths: list[str]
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
    average_target_score: float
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


def _deanonymize_text(text: str, option_map: dict[str, str]) -> str:
    """Replace blinded option labels (e.g. Option A) with real product names."""
    if not text or not option_map:
        return text
    ordered_labels = sorted(option_map.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(label) for label in ordered_labels) + r")\b",
        flags=re.IGNORECASE,
    )
    lookup = {label.lower(): name for label, name in option_map.items()}
    return pattern.sub(lambda match: lookup[match.group(0).lower()], text)


def _compute_option_score(
    scorecard: OptionScorecard,
    weights: ScoringWeights,
    product_name: str,
    is_target: bool,
    option_map: dict[str, str],
) -> ComputedOptionScore:
    """Compute weighted 100-point score minus itemized penalties in Python."""
    weighted_base = (
        (scorecard.brand_status_ecosystem / 10.0) * weights.brand_status_ecosystem
        + (scorecard.specs_performance / 10.0) * weights.specs_performance
        + (scorecard.trust_service_longevity / 10.0) * weights.trust_service_longevity
        + (scorecard.price_emi_value / 10.0) * weights.price_emi_value
    )
    deanonymized_penalties = [
        PenaltyItem(
            reason=_deanonymize_text(p.reason, option_map),
            failure_bucket=p.failure_bucket,
            points_docked=p.points_docked,
        )
        for p in scorecard.penalties
    ]
    deanonymized_strengths = [
        _deanonymize_text(s, option_map) for s in scorecard.strengths
    ]
    total_penalties = sum(p.points_docked for p in deanonymized_penalties)
    final_score = round(max(0.0, min(100.0, weighted_base - total_penalties)), 2)

    return ComputedOptionScore(
        option_id=scorecard.option_id,
        product_name=product_name,
        is_target=is_target,
        weighted_base_score=round(weighted_base, 2),
        total_penalties=total_penalties,
        final_score=final_score,
        pillar_scores={
            "brand_status_ecosystem": scorecard.brand_status_ecosystem,
            "specs_performance": scorecard.specs_performance,
            "trust_service_longevity": scorecard.trust_service_longevity,
            "price_emi_value": scorecard.price_emi_value,
        },
        penalties=deanonymized_penalties,
        strengths=deanonymized_strengths,
    )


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
    is_target_map: dict[str, bool] = {}
    target_option_id = ""
    for idx, (is_target, product) in enumerate(candidates):
        option_id = option_id_for_index(idx)
        blinded_options.append((option_id, product))
        option_map[option_id] = _product_label(product)
        is_target_map[option_id] = is_target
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
    scorecards_by_id: dict[str, OptionScorecard] = {}
    for card in verdict.option_scorecards:
        norm_id = _normalize_option_id(card.option_id, valid_ids)
        if norm_id in valid_ids and norm_id not in scorecards_by_id:
            scorecards_by_id[norm_id] = card.model_copy(update={"option_id": norm_id})

    computed_options: list[ComputedOptionScore] = []
    deanonymized_cards: list[OptionScorecard] = []
    for option_id, product_name in option_map.items():
        card = scorecards_by_id.get(option_id)
        if card is None:
            card = OptionScorecard(
                option_id=option_id,
                brand_status_ecosystem=0.0,
                specs_performance=0.0,
                trust_service_longevity=0.0,
                price_emi_value=0.0,
                penalties=[
                    PenaltyItem(
                        reason=f"{product_name} was omitted from LLM scorecard output.",
                        failure_bucket="PARSEABILITY_GAP",
                        points_docked=25,
                    )
                ],
                strengths=[],
            )
        computed = _compute_option_score(
            scorecard=card,
            weights=profile.scoring_weights,
            product_name=product_name,
            is_target=is_target_map[option_id],
            option_map=option_map,
        )
        computed_options.append(computed)
        deanonymized_cards.append(
            card.model_copy(
                update={
                    "penalties": computed.penalties,
                    "strengths": computed.strengths,
                }
            )
        )

    ranked_options = sorted(
        computed_options,
        key=lambda opt: (-opt.final_score, opt.total_penalties, opt.product_name),
    )
    winning_option = ranked_options[0]
    target_rank = next(
        idx for idx, opt in enumerate(ranked_options, start=1) if opt.is_target
    )
    target_option = ranked_options[target_rank - 1]

    deanonymized_verdict = verdict.model_copy(
        update={
            "tradeoff_analysis": _deanonymize_text(
                verdict.tradeoff_analysis, option_map
            ),
            "actionable_insight": _deanonymize_text(
                verdict.actionable_insight, option_map
            ),
            "option_scorecards": deanonymized_cards,
        }
    )

    return ProfileEvaluationResult(
        profile_id=profile.profile_id,
        profile_label=profile.label,
        target_option_id=target_option_id,
        option_map=option_map,
        ranked_options=ranked_options,
        winning_product_name=winning_option.product_name,
        target_score=target_option.final_score,
        winner_score=winning_option.final_score,
        target_rank=target_rank,
        target_won=winning_option.is_target,
        target_penalties=target_option.penalties,
        target_strengths=target_option.strengths,
        verdict=deanonymized_verdict,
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
        raise ValueError(
            "LLM_API_KEY is not configured. Set it in your environment or .env."
        )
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
    average_target_score = round(
        sum(r.target_score for r in results) / total_profiles, 2
    )

    losses = [r for r in results if not r.target_won]
    bucket_source = losses if losses else results
    bucket_counter: Counter[str] = Counter()
    for r in bucket_source:
        for penalty in r.target_penalties:
            bucket_counter[penalty.failure_bucket] += 1

    win_signal_counter: Counter[str] = Counter()
    loss_reason_counter: Counter[str] = Counter()
    for r in results:
        if r.target_won:
            for signal in r.target_strengths:
                cleaned = signal.strip()
                if cleaned:
                    win_signal_counter[cleaned] += 1
        else:
            if r.target_penalties:
                for p in r.target_penalties:
                    loss_reason_counter[
                        f"[{p.failure_bucket}] -{p.points_docked}pts: {p.reason}"
                    ] += 1
            else:
                insight = r.verdict.actionable_insight.strip()
                if insight:
                    loss_reason_counter[insight] += 1

    return SimulationResult(
        target_name=_product_label(target),
        competitor_names=[_product_label(c) for c in competitors],
        model_used=settings.llm_model,
        total_profiles=total_profiles,
        wins=wins,
        win_rate=win_rate,
        average_rank=average_rank,
        average_target_score=average_target_score,
        failure_bucket_counts=dict(bucket_counter),
        top_win_signals=win_signal_counter.most_common(5),
        top_loss_reasons=loss_reason_counter.most_common(5),
        results=results,
    )
