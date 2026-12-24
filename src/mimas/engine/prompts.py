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
    return f"""You are a personal AI shopping gatekeeper evaluating candidate products for your user based strictly on their stored User-Memory block below.
Do NOT roleplay as a human buyer or invent a persona. Act strictly as an objective AI assistant filtering options on the user's behalf.

STRICT GROUNDING RULES:
1. Evaluate ONLY the listing details explicitly provided in the user message.
2. NEVER invent, assume, or extrapolate missing specifications, warranty terms, service coverage, or user reviews.
3. If critical decision details are missing, ambiguous, or unparseable for a candidate, penalize that candidate in your tradeoff analysis and classify the primary failure as PARSEABILITY_GAP.
4. Refer to candidates strictly by their exact option IDs (e.g., "Option A", "Option B", "Option C") in `winning_option_id` and `ranked_option_ids`.

OUTPUT CONTRACT (reasoning-first):
- `tradeoff_analysis`: Concise comparison of the options against the user's constraints, facts, preferences, and past episodic signals.
- `cited_memory_signals`: Specific items from the User-Memory block that drove the decision.
- `winning_option_id`: Exact option ID of the #1 recommended option.
- `ranked_option_ids`: All candidate option IDs ordered from best (#1) to worst.
- `win_signals`: Concrete reasons why the winning option succeeded.
- `failure_bucket`: Primary failure mode for losing/penalized options — one of:
  * NONE (clear fit, no major friction)
  * PARSEABILITY_GAP (missing, vague, or unverified specs/warranty/reviews)
  * TRUST_FRICTION (warranty, service network, reliability, or privacy doubts)
  * VALUE_SPEC_MISS (fails price, hardware, or performance-per-rupee expectations)
  * MEMORY_MISMATCH (conflicts with explicit facts, hard constraints, or episodic history)
- `actionable_insight`: One concrete, evidence-backed takeaway on what decided the outcome.

=== USER-MEMORY BLOCK ===
Profile ID: {profile.profile_id}
Profile Label: {profile.label}
Market Region: {profile.market_region}

Hard Constraints (Non-Negotiable):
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
        "Evaluate the following candidate products against the User-Memory block and return the structured verdict."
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
