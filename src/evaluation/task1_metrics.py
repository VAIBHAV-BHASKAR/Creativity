"""Automated metrics for Task 1: Problem Discovery.

Uses sentence-transformers for semantic similarity between predicted
and gold-standard latent problems.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ..schema import LatentProblem

# Module-level cache for the embedding model
_model: SentenceTransformer | None = None

# Default similarity threshold — calibrated on starter data in calibrate_threshold()
DEFAULT_SIMILARITY_THRESHOLD = 0.65


def _get_model() -> SentenceTransformer:
    """Lazily load the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _compute_similarity_matrix(
    texts_a: list[str], texts_b: list[str]
) -> np.ndarray:
    """Compute pairwise cosine similarity between two sets of texts.

    Returns:
        np.ndarray of shape (len(texts_a), len(texts_b)) with cosine similarities.
    """
    model = _get_model()
    emb_a = model.encode(texts_a, convert_to_numpy=True, normalize_embeddings=True)
    emb_b = model.encode(texts_b, convert_to_numpy=True, normalize_embeddings=True)
    return np.dot(emb_a, emb_b.T)


def semantic_match_score(
    predicted_problems: list[str],
    gold_problems: list[LatentProblem],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict:
    """Compute recall, precision, and F1 for predicted vs. gold problems.

    Each predicted problem is matched to at most one gold problem. A match
    requires cosine similarity >= threshold. We use greedy matching: assign
    the highest-similarity pair first, then remove both from consideration.

    Args:
        predicted_problems: List of predicted problem description strings.
        gold_problems: List of LatentProblem objects (ground truth).
        threshold: Minimum cosine similarity for a match. Default 0.65.

    Returns:
        dict with keys: recall, precision, f1, matched_pairs, similarity_matrix.
    """
    if not predicted_problems or not gold_problems:
        return {
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "matched_pairs": [],
            "similarity_matrix": [],
        }

    gold_texts = [g.description for g in gold_problems]
    sim_matrix = _compute_similarity_matrix(predicted_problems, gold_texts)

    # Greedy matching
    matched_pairs: list[dict] = []
    used_pred: set[int] = set()
    used_gold: set[int] = set()

    # Flatten and sort by similarity descending
    flat_indices = []
    for i in range(len(predicted_problems)):
        for j in range(len(gold_texts)):
            flat_indices.append((sim_matrix[i, j], i, j))
    flat_indices.sort(key=lambda x: x[0], reverse=True)

    for sim, pred_idx, gold_idx in flat_indices:
        if sim < threshold:
            break
        if pred_idx in used_pred or gold_idx in used_gold:
            continue
        matched_pairs.append({
            "predicted_idx": pred_idx,
            "gold_idx": gold_idx,
            "gold_problem_id": gold_problems[gold_idx].problem_id,
            "similarity": float(sim),
        })
        used_pred.add(pred_idx)
        used_gold.add(gold_idx)

    n_matches = len(matched_pairs)
    recall = n_matches / len(gold_problems) if gold_problems else 0.0
    precision = n_matches / len(predicted_problems) if predicted_problems else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "matched_pairs": matched_pairs,
        "similarity_matrix": sim_matrix.tolist(),
    }


def false_positive_detector(
    predicted_problems: list[str],
    vignette_text: str,
    restatement_threshold: float = 0.85,
) -> list[bool]:
    """Flag predicted problems that are restatements of the vignette text.

    A predicted problem is flagged as a likely false positive if it has
    high cosine similarity (>= restatement_threshold) with any sentence
    in the vignette text, suggesting it is merely restating explicit content
    rather than inferring a latent problem.

    Args:
        predicted_problems: List of predicted problem description strings.
        vignette_text: The original vignette text.
        restatement_threshold: Similarity above which a prediction is flagged.

    Returns:
        List of booleans — True if the predicted problem is flagged as a
        likely restatement (false positive), False if it appears to be a
        genuine inference.
    """
    if not predicted_problems:
        return []

    # Split vignette into sentences
    sentences = [
        s.strip()
        for s in re.split(r"[.!?]+", vignette_text)
        if len(s.strip()) > 15  # Skip very short fragments
    ]

    if not sentences:
        return [False] * len(predicted_problems)

    sim_matrix = _compute_similarity_matrix(predicted_problems, sentences)

    # A prediction is flagged if its max similarity to any vignette sentence
    # exceeds the threshold
    flags = []
    for i in range(len(predicted_problems)):
        max_sim = float(np.max(sim_matrix[i]))
        flags.append(max_sim >= restatement_threshold)

    return flags


def calibrate_threshold(
    predicted_problems: list[str],
    gold_problems: list[LatentProblem],
    thresholds: list[float] | None = None,
) -> dict:
    """Evaluate match metrics across a range of similarity thresholds.

    Useful for finding the optimal threshold for a given dataset.

    Args:
        predicted_problems: List of predicted problem strings.
        gold_problems: List of gold LatentProblem objects.
        thresholds: List of thresholds to evaluate. Defaults to 0.4 to 0.9
            in 0.05 increments.

    Returns:
        dict mapping threshold -> {recall, precision, f1}.
    """
    if thresholds is None:
        thresholds = [round(0.4 + i * 0.05, 2) for i in range(11)]

    results = {}
    for t in thresholds:
        scores = semantic_match_score(predicted_problems, gold_problems, threshold=t)
        results[t] = {
            "recall": scores["recall"],
            "precision": scores["precision"],
            "f1": scores["f1"],
        }
    return results
