"""Automated metrics for Task 3: Generative Synthesis.

Basic quality filters and structural indicators for generated solutions.
LLM-as-judge evaluation is in llm_judge.py.
"""

from __future__ import annotations

import re


def basic_quality_filters(
    response_text: str,
    source_domain: str,
    min_word_count: int = 100,
) -> dict:
    """Apply basic quality filters to a Task 3 response.

    Checks:
    1. Minimum length (>= min_word_count words)
    2. Presence of source domain references
    3. Specificity indicators (numbers, proper nouns, procedural language)

    Args:
        response_text: The model's generated solution text.
        source_domain: The source domain label from the analogy.
        min_word_count: Minimum acceptable word count.

    Returns:
        dict with keys: passes_length, word_count, source_domain_referenced,
        specificity_score, specificity_indicators, overall_pass.
    """
    words = response_text.split()
    word_count = len(words)
    passes_length = word_count >= min_word_count

    # Check for source domain references
    domain_terms = source_domain.lower().replace("_", " ").split()
    text_lower = response_text.lower()
    source_domain_referenced = any(term in text_lower for term in domain_terms)

    # Specificity indicators
    specificity_indicators = {
        "contains_numbers": bool(re.search(r"\b\d+(?:\.\d+)?(?:\s*%|\s*percent)?\b", response_text)),
        "contains_proper_nouns": bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", response_text)),
        "contains_procedural_language": bool(
            re.search(
                r"\b(?:step\s+\d|first|second|third|phase\s+\d|implement|deploy|establish|create|design)\b",
                text_lower,
            )
        ),
        "contains_conditional_logic": bool(
            re.search(
                r"\b(?:if|when|unless|provided\s+that|in\s+cases?\s+where)\b",
                text_lower,
            )
        ),
        "contains_quantitative_targets": bool(
            re.search(
                r"\b\d+\s*(?:%|percent|hours?|days?|weeks?|minutes?|units?)\b",
                text_lower,
            )
        ),
    }

    # Specificity score: fraction of indicators present
    specificity_score = sum(specificity_indicators.values()) / len(
        specificity_indicators
    )

    overall_pass = passes_length and source_domain_referenced

    return {
        "passes_length": passes_length,
        "word_count": word_count,
        "source_domain_referenced": source_domain_referenced,
        "specificity_score": round(specificity_score, 2),
        "specificity_indicators": specificity_indicators,
        "overall_pass": overall_pass,
    }
