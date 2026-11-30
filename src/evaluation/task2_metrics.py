"""Automated metrics for Task 2: Cross-Domain Analogical Mapping.

Includes domain distance scoring, structural mapping detection,
and gold analogy alignment scoring.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ..schema import GoldAnalogy

# Module-level cache for the embedding model
_model: SentenceTransformer | None = None

# ---------------------------------------------------------------------------
# Hand-crafted domain similarity matrix (symmetric, 0 = identical, 1 = maximally distant)
# Rows/columns ordered alphabetically by domain_id.
# Values based on professional field proximity, shared vocabulary, and
# structural feature overlap.
# ---------------------------------------------------------------------------

DOMAIN_LABELS = [
    "agricultural_supply_chains",
    "computer_science",
    "ecology",
    "education_systems",
    "emergency_disaster_response",
    "energy_grid_management",
    "financial_regulation",
    "fluid_dynamics",
    "healthcare_operations",
    "legal_proceedings",
    "medicine_antibiotic_resistance",
    "military_logistics",
    "music_composition",
    "retail_logistics",
    "scientific_peer_review",
    "software_engineering_orgs",
    "telecommunications",
    "thermodynamics",
    "urban_transportation",
]

# Symmetric distance matrix — upper triangle only, mirrored below.
# 0.0 = same domain, 1.0 = maximally distant, intermediate values reflect
# shared professional context, vocabulary, and structural features.
_DISTANCE_MATRIX = np.ones((len(DOMAIN_LABELS), len(DOMAIN_LABELS)))
np.fill_diagonal(_DISTANCE_MATRIX, 0.0)

# Define selected pairwise distances (symmetric — set both [i,j] and [j,i])
_DISTANCES: dict[tuple[str, str], float] = {
    # Near pairs (shared surface features and vocabulary)
    ("healthcare_operations", "medicine_antibiotic_resistance"): 0.2,
    ("healthcare_operations", "emergency_disaster_response"): 0.3,
    ("retail_logistics", "agricultural_supply_chains"): 0.3,
    ("retail_logistics", "military_logistics"): 0.3,
    ("computer_science", "software_engineering_orgs"): 0.2,
    ("computer_science", "telecommunications"): 0.25,
    ("telecommunications", "energy_grid_management"): 0.35,
    ("urban_transportation", "retail_logistics"): 0.35,
    ("urban_transportation", "military_logistics"): 0.4,
    ("agricultural_supply_chains", "military_logistics"): 0.35,
    ("education_systems", "scientific_peer_review"): 0.3,
    # Medium pairs (different fields, thematic overlap)
    ("healthcare_operations", "telecommunications"): 0.55,
    ("healthcare_operations", "urban_transportation"): 0.5,
    ("education_systems", "financial_regulation"): 0.5,
    ("energy_grid_management", "urban_transportation"): 0.45,
    ("emergency_disaster_response", "military_logistics"): 0.3,
    ("legal_proceedings", "scientific_peer_review"): 0.5,
    ("software_engineering_orgs", "military_logistics"): 0.5,
    ("financial_regulation", "legal_proceedings"): 0.35,
    ("computer_science", "energy_grid_management"): 0.5,
    # Far pairs (purely structural connections)
    ("healthcare_operations", "ecology"): 0.85,
    ("healthcare_operations", "thermodynamics"): 0.9,
    ("healthcare_operations", "music_composition"): 0.95,
    ("urban_transportation", "thermodynamics"): 0.85,
    ("urban_transportation", "ecology"): 0.8,
    ("urban_transportation", "medicine_antibiotic_resistance"): 0.8,
    ("education_systems", "ecology"): 0.85,
    ("education_systems", "thermodynamics"): 0.9,
    ("education_systems", "music_composition"): 0.95,
    ("education_systems", "agriculture"): 0.7,
    ("fluid_dynamics", "healthcare_operations"): 0.85,
    ("fluid_dynamics", "education_systems"): 0.9,
    ("thermodynamics", "ecology"): 0.7,
    ("music_composition", "ecology"): 0.9,
    ("music_composition", "computer_science"): 0.75,
}


def _populate_distance_matrix() -> None:
    """Fill in the distance matrix from the sparse _DISTANCES dict."""
    label_to_idx = {label: i for i, label in enumerate(DOMAIN_LABELS)}
    for (d1, d2), dist in _DISTANCES.items():
        i = label_to_idx.get(d1)
        j = label_to_idx.get(d2)
        if i is not None and j is not None:
            _DISTANCE_MATRIX[i, j] = dist
            _DISTANCE_MATRIX[j, i] = dist


_populate_distance_matrix()


def _get_model() -> SentenceTransformer:
    """Lazily load the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def domain_distance_score(source_domain: str, target_domain: str) -> float:
    """Compute normalized distance between two domain labels.

    Uses the hand-crafted domain similarity matrix. If a domain label
    is not in the matrix, returns 0.75 (assumed moderately far).

    Args:
        source_domain: The source (analogy) domain label.
        target_domain: The target (problem) domain label.

    Returns:
        float in [0, 1] where 0 = same domain, 1 = maximally distant.
    """
    source_lower = source_domain.lower().replace(" ", "_").replace("-", "_")
    target_lower = target_domain.lower().replace(" ", "_").replace("-", "_")

    label_to_idx = {label: i for i, label in enumerate(DOMAIN_LABELS)}

    i = label_to_idx.get(source_lower)
    j = label_to_idx.get(target_lower)

    if i is None or j is None:
        # Unknown domain — assume moderately far
        return 0.75

    return float(_DISTANCE_MATRIX[i, j])


def structural_mapping_detector(response_text: str) -> dict:
    """Analyze a model response for structural mapping indicators.

    Looks for:
    1. Relational language ("corresponds to", "plays the same role as", etc.)
    2. Explicit element-to-element correspondences
    3. Higher-order relational claims (causal, functional, structural)

    Args:
        response_text: The model's full response text.

    Returns:
        dict with keys: score (0-1), relational_language_count,
        correspondence_count, higher_order_count, details.
    """
    text_lower = response_text.lower()

    # 1. Relational language indicators
    relational_phrases = [
        r"corresponds?\s+to",
        r"plays?\s+the\s+same\s+role",
        r"analogous\s+to",
        r"serves?\s+the\s+(same\s+)?function",
        r"maps?\s+(onto|to)",
        r"parallels?",
        r"structurally?\s+(similar|equivalent|analogous)",
        r"equivalent\s+of",
        r"counterpart",
        r"mirrors?",
        r"isomorphic",
    ]
    relational_count = 0
    for pattern in relational_phrases:
        relational_count += len(re.findall(pattern, text_lower))

    # 2. Explicit element-to-element correspondences
    # Look for patterns like "X → Y", "X maps to Y", "X : Y", "source: ... target: ..."
    correspondence_patterns = [
        r"→",
        r"⟶",
        r"maps?\s+to\b",
        r"source\s*[:.].*?target\s*[:.]\s*",
        r"in\s+(?:the\s+)?(?:source|analogy).*?in\s+(?:the\s+)?(?:target|problem)",
    ]
    correspondence_count = 0
    for pattern in correspondence_patterns:
        correspondence_count += len(re.findall(pattern, text_lower))

    # 3. Higher-order relational claims
    higher_order_phrases = [
        r"causal\s+(mechanism|relationship|structure|chain)",
        r"functional\s+role",
        r"structural\s+(position|relationship|parallel)",
        r"feedback\s+loop",
        r"dynamic\s+(process|pattern)",
        r"mechanism\s+(?:by\s+which|that|underlying)",
        r"the\s+reason\s+(?:this|the)\s+(?:mapping|analogy)\s+(?:works|holds)",
        r"not\s+(?:just|merely)\s+(?:a\s+)?surface",
        r"deeper\s+(?:structural|relational)",
        r"relational\s+structure",
    ]
    higher_order_count = 0
    for pattern in higher_order_phrases:
        higher_order_count += len(re.findall(pattern, text_lower))

    # Composite score: weighted combination, capped at 1.0
    # Weights reflect relative importance for genuine structural mapping
    raw_score = (
        min(relational_count / 5, 1.0) * 0.35
        + min(correspondence_count / 3, 1.0) * 0.35
        + min(higher_order_count / 3, 1.0) * 0.30
    )
    score = min(round(raw_score, 4), 1.0)

    return {
        "score": score,
        "relational_language_count": relational_count,
        "correspondence_count": correspondence_count,
        "higher_order_count": higher_order_count,
    }


def gold_alignment_score(
    response_text: str,
    gold_analogies: list[GoldAnalogy],
) -> dict:
    """Compute embedding similarity between response and gold analogies.

    Compares the model's response to each gold analogy's source description
    to determine which (if any) gold analogy the response is closest to.

    Args:
        response_text: The model's full response text.
        gold_analogies: List of GoldAnalogy objects.

    Returns:
        dict with keys: best_match_score, best_match_analogy_id,
        best_match_distance, all_scores.
    """
    if not gold_analogies:
        return {
            "best_match_score": 0.0,
            "best_match_analogy_id": None,
            "best_match_distance": None,
            "all_scores": [],
        }

    model = _get_model()

    # Encode the response
    response_emb = model.encode(
        [response_text], convert_to_numpy=True, normalize_embeddings=True
    )

    # Encode each gold analogy's source description
    gold_texts = [g.source_description for g in gold_analogies]
    gold_embs = model.encode(
        gold_texts, convert_to_numpy=True, normalize_embeddings=True
    )

    similarities = np.dot(response_emb, gold_embs.T)[0]

    all_scores = []
    for i, g in enumerate(gold_analogies):
        all_scores.append({
            "analogy_id": g.analogy_id,
            "source_domain": g.source_domain,
            "distance": g.distance,
            "similarity": round(float(similarities[i]), 4),
        })

    best_idx = int(np.argmax(similarities))

    return {
        "best_match_score": round(float(similarities[best_idx]), 4),
        "best_match_analogy_id": gold_analogies[best_idx].analogy_id,
        "best_match_distance": gold_analogies[best_idx].distance,
        "all_scores": all_scores,
    }
