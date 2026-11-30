"""Human evaluation rubric definitions and scoring helpers.

Provides the standard rubric used for human annotation of Task 3 responses.
"""

from __future__ import annotations

from ..schema import EvaluationDimension

# ---------------------------------------------------------------------------
# Standard rubric (shared across all Task 3 items unless overridden)
# ---------------------------------------------------------------------------

STANDARD_RUBRIC: list[EvaluationDimension] = [
    EvaluationDimension(
        dimension="structural_leverage",
        score_1=(
            "The response mentions the source domain in passing but does not "
            "use any specific structural principle from it to derive the solution. "
            "The solution could have been generated without the analogy."
        ),
        score_3=(
            "The response uses the source domain concept to motivate the general "
            "direction of the solution, but the structural mapping is loose — "
            "specific elements of the analogy are not exploited in the design."
        ),
        score_5=(
            "The response explicitly leverages multiple structural elements from "
            "the mapping to derive specific design choices. The solution could not "
            "have been generated without the structural insight from the source domain."
        ),
    ),
    EvaluationDimension(
        dimension="specificity",
        score_1=(
            "The response offers vague, high-level suggestions without operational "
            "detail. A practitioner could not evaluate feasibility from the description."
        ),
        score_3=(
            "The response includes some concrete elements (specific mechanisms, "
            "criteria, or procedures) but leaves important operational details "
            "unaddressed."
        ),
        score_5=(
            "The response provides a detailed, implementable proposal with specific "
            "mechanisms, parameters, and procedures. A domain practitioner could "
            "evaluate feasibility from the description alone."
        ),
    ),
    EvaluationDimension(
        dimension="novelty",
        score_1=(
            "The response proposes only standard, well-known approaches from the "
            "target domain. The analogical framework adds no new insight."
        ),
        score_3=(
            "The response uses the analogical framework to propose at least one "
            "design feature that goes beyond standard practice in the target domain."
        ),
        score_5=(
            "The response proposes a genuinely novel intervention design principle "
            "that a domain practitioner would recognize as non-obvious and "
            "insightful."
        ),
    ),
    EvaluationDimension(
        dimension="feasibility",
        score_1=(
            "The proposal requires unrealistic changes, ignores critical "
            "constraints, or assumes resources far beyond what is available."
        ),
        score_3=(
            "The proposal is conceptually feasible but requires significant "
            "investment or organizational change. Major constraints are "
            "acknowledged but not fully addressed."
        ),
        score_5=(
            "The proposal is realistic, accounts for practical constraints, "
            "and suggests a phased implementation approach. A domain leader "
            "could consider piloting it."
        ),
    ),
]


def format_rubric_for_annotation(
    rubric: list[EvaluationDimension] | None = None,
) -> str:
    """Format the rubric as plain text for human annotators.

    Args:
        rubric: Optional custom rubric. Uses STANDARD_RUBRIC if None.

    Returns:
        Formatted string suitable for inclusion in annotation instructions.
    """
    if rubric is None:
        rubric = STANDARD_RUBRIC

    lines = ["EVALUATION RUBRIC", "=" * 60, ""]
    for dim in rubric:
        lines.append(f"Dimension: {dim.dimension.upper().replace('_', ' ')}")
        lines.append("-" * 40)
        lines.append(f"  Score 1: {dim.score_1}")
        lines.append(f"  Score 3: {dim.score_3}")
        lines.append(f"  Score 5: {dim.score_5}")
        lines.append("")
    return "\n".join(lines)


def compute_composite_score(
    scores: dict[str, float],
    weights: dict[str, float] | None = None,
) -> float:
    """Compute a weighted composite score from dimension scores.

    Args:
        scores: Dict mapping dimension name to score (1-5).
        weights: Optional weights. Defaults to equal weight for all dimensions.

    Returns:
        Weighted average score.
    """
    if weights is None:
        weights = {dim: 1.0 for dim in scores}

    total_weight = sum(weights.get(dim, 0.0) for dim in scores)
    if total_weight == 0:
        return 0.0

    weighted_sum = sum(
        scores[dim] * weights.get(dim, 0.0) for dim in scores
    )
    return round(weighted_sum / total_weight, 2)
