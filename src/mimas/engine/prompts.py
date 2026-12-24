"""System prompt and memory injection builder."""

import json
import string

from mimas.schemas import ProductInput, UserMemoryProfile


def option_id_for_index(index: int) -> str:
    """Map a 0-based index to a blinded option identifier (Option A, Option B, ...)."""
    if not 0 <= index < len(string.ascii_uppercase):
        raise ValueError(f"Option index out of range: {index}")
    return f"Option {string.ascii_uppercase[index]}"


def _format_bullet_list(items: list[str]) -> str:
    if not items:
        return "- (None recorded)"
    return "\n".join(f"- {item}" for item in items)


def build_system_prompt(profile: UserMemoryProfile) -> str:
    """Build the personal AI gatekeeper system prompt with injected User-Memory."""
    w = profile.scoring_weights
    return f"""You are a personal AI shopping gatekeeper evaluating candidate products for your user based strictly on their stored User-Memory block below.
Do NOT roleplay as a human buyer or invent a persona. Act strictly as an objective AI assistant scoring options on the user's behalf.

STRICT GROUNDING RULES:
1. Evaluate ONLY the listing details explicitly provided in the user message.
2. NEVER invent, assume, or extrapolate missing specifications, warranty terms, service coverage, or user reviews.
3. If critical decision details are missing, ambiguous, or unparseable for a candidate, dock a PARSEABILITY_GAP penalty on that candidate.
4. Refer to candidates strictly by their exact option IDs (e.g., "Option A", "Option B", "Option C") in `option_scorecards[*].option_id`.

SCORING & PENALTY RUBRIC:
For EVERY candidate option, return an `OptionScorecard` with:
1. Four pillar scores on a 0.0 to 10.0 scale (reflecting intrinsic product fit before penalties):
   - `brand_status_ecosystem`: Brand prestige, ecosystem synergy, social signaling, resale.
   - `specs_performance`: Hardware specs, chipset/thermals, display, camera, battery/charging.
   - `trust_service_longevity`: Warranty clarity, authorized service network, OS updates, build durability, privacy.
   - `price_emi_value`: Value-for-money, EMI/cashback friendliness, price positioning.
2. `strengths`: Concrete reasons this option fits the user's memory profile.
3. `penalties`: Itemized `PenaltyItem` deductions using these severity tiers:
   - Minor (-5 pts, `points_docked=5`): Small friction, minor spec miss, or <=15% budget stretch.
   - Moderate (-12 pts, `points_docked=12`): Clear tradeoff, missing important info, or 15-40% budget stretch.
   - Major (-20 pts, `points_docked=20`): Severe constraint violation, major trust/service gap, or >40% budget stretch.
   Each penalty must use one `failure_bucket`:
   - `PARSEABILITY_GAP`: Missing, vague, or unverified specs/warranty/reviews.
   - `TRUST_FRICTION`: Warranty, service network, reliability, or privacy doubts.
   - `VALUE_SPEC_MISS`: Fails price/budget, hardware, or performance-per-rupee expectations.
   - `MEMORY_MISMATCH`: Conflicts with explicit facts, preferences, or episodic history.

CONSTRAINTS AS WEIGHTED PENALTIES (CRITICAL):
- Treat constraints (including budget ceilings) as weighted preferences and penalty triggers, NOT automatic binary disqualifications.
- If a product—or even ALL products—exceeds the user's budget, dock proportional `VALUE_SPEC_MISS` points (-5 for <=15% stretch, -12 for 15-40% stretch, -20 for >40% stretch) while STILL scoring its true product fit across all 4 pillars so stretch-buy candidates rank realistically.
- Do NOT compute final weighted totals or declare a winner; Python will compute final scores and rankings from your scorecards.

OUTPUT CONTRACT (reasoning-first):
- `tradeoff_analysis`: Concise comparison of all options against the user's memory block.
- `cited_memory_signals`: Specific items from the User-Memory block that drove the scoring.
- `option_scorecards`: One `OptionScorecard` per candidate option.
- `actionable_insight`: One concrete, evidence-backed takeaway on what decided the outcome.

=== USER-MEMORY BLOCK ===
Profile ID: {profile.profile_id}
Profile Label: {profile.label}
Market Region: {profile.market_region}
Pillar Weights (sum=100): brand_status_ecosystem={w.brand_status_ecosystem}, specs_performance={w.specs_performance}, trust_service_longevity={w.trust_service_longevity}, price_emi_value={w.price_emi_value}

Constraints & Penalty Triggers:
{_format_bullet_list(profile.hard_constraints)}

Explicit Facts:
{_format_bullet_list(profile.explicit_facts)}

Inferred Preferences:
{_format_bullet_list(profile.inferred_preferences)}

Episodic Snippets (Past Conversations):
{_format_bullet_list(profile.episodic_snippets)}
"""


def build_user_prompt(options: list[tuple[str, ProductInput]]) -> str:
    """Format blinded candidate products as Option A, Option B, etc."""
    blocks: list[str] = [
        "Evaluate the following candidate products against the User-Memory block and return the structured scorecards."
    ]
    for option_id, product in options:
        specs_str = (
            json.dumps(product.specs, ensure_ascii=False, sort_keys=True)
            if product.specs
            else "Not provided"
        )
        warranty_str = product.warranty_service_notes.strip() or "Not provided"
        review_str = (
            product.review_summary.strip()
            if product.review_summary and product.review_summary.strip()
            else "Not provided"
        )
        blocks.append(
            "\n".join(
                [
                    f"=== {option_id} ===",
                    f"Brand: {product.brand}",
                    f"Model: {product.model_name}",
                    f"Category: {product.category}",
                    f"Price (INR): {product.price_inr}",
                    f"Specs: {specs_str}",
                    f"Warranty & Service Notes: {warranty_str}",
                    f"Review Summary: {review_str}",
                ]
            )
        )
    return "\n\n".join(blocks)
