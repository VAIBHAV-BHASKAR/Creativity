"""Statistical tests for benchmark result analysis.

All functions operate on numpy arrays and use scipy for statistical tests.
Randomness is seeded where applicable for reproducibility.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def friedman_test(scores_matrix: np.ndarray) -> dict:
    """Non-parametric repeated-measures test across models.

    Tests whether there are significant differences among models when
    each model is evaluated on the same set of items.

    Args:
        scores_matrix: Array of shape (n_items, n_models). Each row is
            an item, each column is a model's score for that item.

    Returns:
        dict with keys: statistic, p_value, n_items, n_models, significant
        (at alpha=0.05).
    """
    n_items, n_models = scores_matrix.shape

    if n_models < 3:
        raise ValueError("Friedman test requires at least 3 groups (models).")
    if n_items < 2:
        raise ValueError("Friedman test requires at least 2 items.")

    statistic, p_value = stats.friedmanchisquare(
        *[scores_matrix[:, i] for i in range(n_models)]
    )

    return {
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 6),
        "n_items": n_items,
        "n_models": n_models,
        "significant": p_value < 0.05,
    }


def nemenyi_posthoc(scores_matrix: np.ndarray, alpha: float = 0.05) -> dict:
    """Nemenyi post-hoc test for pairwise comparisons after Friedman.

    Computes average ranks for each model and the critical difference (CD)
    for determining significant pairwise differences.

    Args:
        scores_matrix: Array of shape (n_items, n_models).
        alpha: Significance level. Default 0.05.

    Returns:
        dict with keys: average_ranks, critical_difference, pairwise_significant
        (matrix of booleans), q_alpha.
    """
    n_items, n_models = scores_matrix.shape

    # Compute ranks per item (row)
    ranks = np.zeros_like(scores_matrix, dtype=float)
    for i in range(n_items):
        ranks[i] = stats.rankdata(scores_matrix[i])

    average_ranks = ranks.mean(axis=0)

    # Nemenyi critical value (q_alpha)
    # Using the studentized range distribution approximation
    # For alpha=0.05, common q_alpha values by k (number of groups):
    # These are from standard Nemenyi tables
    q_table_005 = {
        3: 2.343,
        4: 2.569,
        5: 2.728,
        6: 2.850,
        7: 2.949,
        8: 3.031,
        9: 3.102,
        10: 3.164,
    }
    q_table_010 = {
        3: 2.052,
        4: 2.291,
        5: 2.459,
        6: 2.589,
        7: 2.693,
        8: 2.780,
        9: 2.855,
        10: 2.920,
    }

    table = q_table_005 if alpha <= 0.05 else q_table_010
    q_alpha = table.get(n_models, 3.164)  # Default to k=10 value

    cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_items))

    # Pairwise significance
    pairwise = np.zeros((n_models, n_models), dtype=bool)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            if abs(average_ranks[i] - average_ranks[j]) > cd:
                pairwise[i, j] = True
                pairwise[j, i] = True

    return {
        "average_ranks": [round(r, 4) for r in average_ranks.tolist()],
        "critical_difference": round(float(cd), 4),
        "pairwise_significant": pairwise.tolist(),
        "q_alpha": q_alpha,
    }


def cliffs_delta(group1: np.ndarray, group2: np.ndarray) -> dict:
    """Cliff's delta effect size between two groups.

    A non-parametric effect size measure. Values range from -1 to 1:
    - |d| < 0.147: negligible
    - |d| < 0.33: small
    - |d| < 0.474: medium
    - |d| >= 0.474: large

    Args:
        group1: Array of scores for group 1.
        group2: Array of scores for group 2.

    Returns:
        dict with keys: delta, magnitude, n1, n2.
    """
    n1 = len(group1)
    n2 = len(group2)

    if n1 == 0 or n2 == 0:
        return {"delta": 0.0, "magnitude": "negligible", "n1": n1, "n2": n2}

    # Count dominance
    more = 0
    less = 0
    for x in group1:
        for y in group2:
            if x > y:
                more += 1
            elif x < y:
                less += 1

    delta = (more - less) / (n1 * n2)

    abs_delta = abs(delta)
    if abs_delta < 0.147:
        magnitude = "negligible"
    elif abs_delta < 0.33:
        magnitude = "small"
    elif abs_delta < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"

    return {
        "delta": round(float(delta), 4),
        "magnitude": magnitude,
        "n1": n1,
        "n2": n2,
    }


def spearman_distance_performance(
    distances: np.ndarray, scores: np.ndarray
) -> dict:
    """Spearman correlation between analogical distance and performance.

    Tests whether models perform worse on more distant analogies.

    Args:
        distances: Array of analogical distance values.
        scores: Array of corresponding performance scores.

    Returns:
        dict with keys: rho, p_value, n, significant (at alpha=0.05).
    """
    if len(distances) != len(scores):
        raise ValueError("distances and scores must have the same length.")
    if len(distances) < 3:
        raise ValueError("Need at least 3 observations for Spearman correlation.")

    rho, p_value = stats.spearmanr(distances, scores)

    return {
        "rho": round(float(rho), 4),
        "p_value": round(float(p_value), 6),
        "n": len(distances),
        "significant": p_value < 0.05,
    }


def krippendorff_alpha(
    ratings_matrix: np.ndarray,
    level: str = "ordinal",
) -> dict:
    """Compute Krippendorff's alpha for inter-rater reliability.

    Args:
        ratings_matrix: Array of shape (n_raters, n_items). Use np.nan
            for missing ratings.
        level: Measurement level — 'nominal', 'ordinal', 'interval', 'ratio'.

    Returns:
        dict with keys: alpha, n_raters, n_items, level.
    """
    n_raters, n_items = ratings_matrix.shape

    # Collect all non-NaN values
    all_values = sorted(set(
        v for row in ratings_matrix for v in row if not np.isnan(v)
    ))

    if len(all_values) < 2:
        return {
            "alpha": 1.0,
            "n_raters": n_raters,
            "n_items": n_items,
            "level": level,
        }

    # Distance function based on measurement level
    def _distance(v1: float, v2: float) -> float:
        if level == "nominal":
            return 0.0 if v1 == v2 else 1.0
        elif level == "ordinal":
            # Ordinal distance based on rank positions
            i1 = all_values.index(v1)
            i2 = all_values.index(v2)
            # Sum of values between ranks
            low, high = min(i1, i2), max(i1, i2)
            g = sum(1 for k in range(low, high + 1)) - 1
            return float(g * g)
        elif level == "interval":
            return (v1 - v2) ** 2
        elif level == "ratio":
            return ((v1 - v2) / (v1 + v2)) ** 2 if (v1 + v2) != 0 else 0.0
        else:
            raise ValueError(f"Unknown level: {level}")

    # Compute observed disagreement (Do)
    do_numerator = 0.0
    do_denominator = 0.0

    for j in range(n_items):
        col = ratings_matrix[:, j]
        valid = col[~np.isnan(col)]
        m = len(valid)
        if m < 2:
            continue
        for i1 in range(m):
            for i2 in range(i1 + 1, m):
                do_numerator += _distance(valid[i1], valid[i2])
        do_denominator += m - 1

    if do_denominator == 0:
        return {
            "alpha": 1.0,
            "n_raters": n_raters,
            "n_items": n_items,
            "level": level,
        }

    do = do_numerator / do_denominator

    # Compute expected disagreement (De)
    # Collect frequency distribution of all ratings
    all_ratings = []
    for j in range(n_items):
        col = ratings_matrix[:, j]
        all_ratings.extend(col[~np.isnan(col)].tolist())

    n_total = len(all_ratings)
    if n_total < 2:
        return {
            "alpha": 1.0,
            "n_raters": n_raters,
            "n_items": n_items,
            "level": level,
        }

    de_numerator = 0.0
    for i, v1 in enumerate(all_ratings):
        for v2 in all_ratings[i + 1:]:
            de_numerator += _distance(v1, v2)

    de = de_numerator / (n_total * (n_total - 1) / 2)

    alpha = 1.0 - do / de if de > 0 else 1.0

    return {
        "alpha": round(float(alpha), 4),
        "n_raters": n_raters,
        "n_items": n_items,
        "level": level,
    }
