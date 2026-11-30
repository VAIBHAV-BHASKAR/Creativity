#!/usr/bin/env python3
"""Ready-to-use visualization script for CreativeTransferBench.

Loads a pilot report JSON, reshapes data for every visualization function,
and generates all 13 publication-quality figures. Can also generate demo
plots with synthetic data for development and testing.

Usage:
    # From a pilot report
    python scripts/generate_plots.py --report pilot_outputs/20240101_120000/pilot_report.json

    # Generate demo plots with synthetic data (no API calls needed)
    python scripts/generate_plots.py --demo

    # Custom output directory
    python scripts/generate_plots.py --report report.json --output-dir ./figures

    # Select specific figures
    python scripts/generate_plots.py --demo --figures 1 2 3 4 11
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add project root to path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from analysis.visualizations import (
    CONDITION_LABELS,
    plot_condition_effect,
    plot_critical_difference_diagram,
    plot_difficulty_gradient,
    plot_distance_band_analysis,
    plot_distance_vs_performance,
    plot_domain_heatmap,
    plot_effect_size_forest,
    plot_gick_holyoak_comparison,
    plot_headline_comparison,
    plot_interrater_reliability,
    plot_cross_task_heatmap,
    plot_task3_radar,
)
from analysis.statistical_tests import cliffs_delta, nemenyi_posthoc


# ---------------------------------------------------------------------------
# Data reshaping: pilot_report.json -> visualization function inputs
# ---------------------------------------------------------------------------

def _get_models(report: dict) -> list[str]:
    """Extract sorted model list from report."""
    return sorted(report.get("summary", {}).keys())


def reshape_headline_comparison(report: dict) -> tuple[dict, dict, dict]:
    """Reshape for plot_headline_comparison.

    Returns:
        (task1_scores, task2_scores, task3_scores) — model -> score
    """
    summary = report.get("summary", {})
    task1 = {}
    task2 = {}
    task3 = {}

    for model, s in summary.items():
        short = _short_model_name(model)
        task1[short] = s.get("task1_f1", 0.0)
        task2[short] = s.get("task2_gold_alignment", 0.0)
        # Task 3: use judge composite if available, else specificity (0-1 -> 1-5)
        if "task3_judge_composite" in s:
            task3[short] = s["task3_judge_composite"]
        else:
            task3[short] = 1.0 + s.get("task3_specificity", 0.0) * 4.0

    return task1, task2, task3


def reshape_condition_effect(report: dict, task: str) -> dict[str, dict[str, float]]:
    """Reshape for plot_condition_effect.

    Returns:
        model -> {condition -> score}
    """
    task_summary = report.get(task, {}).get("summary", {})
    result = {}

    for model, data in task_summary.items():
        short = _short_model_name(model)
        by_cond = data.get("by_condition", {})
        result[short] = {}
        for cond in ["zero_shot", "instructed", "few_shot"]:
            cond_data = by_cond.get(cond, {})
            if task == "task1":
                result[short][cond] = cond_data.get("f1", 0.0)
            elif task == "task2":
                result[short][cond] = cond_data.get("structural_mapping", 0.0)
            elif task == "task3":
                result[short][cond] = cond_data.get("judge_composite",
                                                      cond_data.get("specificity", 0.0))

    return result


def reshape_distance_vs_performance(report: dict) -> list[dict]:
    """Reshape for plot_distance_vs_performance.

    Each point is one (model, problem, condition) with its best-match distance.
    """
    data_points = []
    task2_raw = report.get("task2", {}).get("raw", [])

    dist_val_map = {"near": 0.2, "medium": 0.5, "far": 0.85}

    for r in task2_raw:
        dist_label = r.get("best_match_distance")
        score = r.get("gold_alignment_score", 0.0)
        if dist_label and score > 0:
            data_points.append({
                "model": _short_model_name(r.get("model", "")),
                "distance": dist_val_map.get(dist_label, 0.5),
                "score": score,
                "distance_label": dist_label,
            })

    return data_points


def reshape_task3_radar(report: dict) -> dict[str, dict[str, float]]:
    """Reshape for plot_task3_radar.

    Returns:
        model -> {dimension -> avg_score (1-5)}
    """
    t3_summary = report.get("task3", {}).get("summary", {})
    result = {}

    for model, data in t3_summary.items():
        short = _short_model_name(model)
        js = data.get("judge_scores", {})
        if js:
            result[short] = js

    return result


def reshape_cross_task_heatmap(report: dict) -> dict[str, dict[str, float]]:
    """Reshape for plot_cross_task_heatmap.

    Returns:
        model -> {task_condition_label -> normalized_score}
    """
    models = _get_models(report)
    result = {}

    for model in models:
        short = _short_model_name(model)
        result[short] = {}

        # Task 1 by condition
        t1_cond = report.get("task1", {}).get("summary", {}).get(model, {}).get("by_condition", {})
        for cond in ["zero_shot", "instructed", "few_shot"]:
            label = f"T1_{cond[:4]}"
            result[short][label] = t1_cond.get(cond, {}).get("f1", 0.0)

        # Task 2 by condition
        t2_cond = report.get("task2", {}).get("summary", {}).get(model, {}).get("by_condition", {})
        for cond in ["zero_shot", "instructed", "few_shot"]:
            label = f"T2_{cond[:4]}"
            result[short][label] = t2_cond.get(cond, {}).get("structural_mapping", 0.0)

        # Task 3 by condition
        t3_cond = report.get("task3", {}).get("summary", {}).get(model, {}).get("by_condition", {})
        for cond in ["zero_shot", "instructed", "few_shot"]:
            label = f"T3_{cond[:4]}"
            raw = t3_cond.get(cond, {}).get("judge_composite",
                                             t3_cond.get(cond, {}).get("specificity", 0.0))
            # Normalize Task 3 from 1-5 to 0-1 if judge composite
            if raw > 1.0:
                raw = (raw - 1.0) / 4.0
            result[short][label] = raw

    return result


def reshape_difficulty_gradient(report: dict) -> dict[str, dict[str, float]]:
    """Reshape for plot_difficulty_gradient.

    Returns:
        model -> {"obvious": recall, "moderate": recall, "subtle": recall}
    """
    t1_summary = report.get("task1", {}).get("summary", {})
    result = {}

    for model, data in t1_summary.items():
        short = _short_model_name(model)
        result[short] = data.get("by_difficulty", {})

    return result


def reshape_distance_band(report: dict) -> dict[str, dict[str, float]]:
    """Reshape for plot_distance_band_analysis.

    Returns:
        model -> {"near": score, "medium": score, "far": score}
    """
    t2_summary = report.get("task2", {}).get("summary", {})
    result = {}

    for model, data in t2_summary.items():
        short = _short_model_name(model)
        result[short] = data.get("by_distance", {})

    return result


def reshape_domain_heatmap(report: dict, task: str) -> dict[str, dict[str, float]]:
    """Reshape for plot_domain_heatmap.

    Returns:
        model -> {domain -> score}
    """
    task_summary = report.get(task, {}).get("summary", {})
    result = {}

    for model, data in task_summary.items():
        short = _short_model_name(model)
        by_domain = data.get("by_domain", {})
        result[short] = {}
        for domain, scores in by_domain.items():
            if isinstance(scores, dict):
                # Take first available metric
                result[short][domain] = next(iter(scores.values()), 0.0)
            else:
                result[short][domain] = scores

    return result


def reshape_gick_holyoak(report: dict) -> dict[str, dict[str, float]]:
    """Reshape for plot_gick_holyoak_comparison.

    Returns:
        model -> {"zero_shot": rate, "instructed": rate, "few_shot": rate}
    """
    return reshape_condition_effect(report, "task1")


def compute_effect_sizes(report: dict) -> list[dict]:
    """Compute Cliff's delta between models for the effect size forest plot.

    Returns pairs of (model_a vs model_b) with their delta and magnitude.
    """
    models = _get_models(report)
    if len(models) < 2:
        return []

    comparisons = []
    task1_raw = report.get("task1", {}).get("raw", [])

    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            m1_scores = np.array([r["f1"] for r in task1_raw if r["model"] == m1])
            m2_scores = np.array([r["f1"] for r in task1_raw if r["model"] == m2])

            if len(m1_scores) > 0 and len(m2_scores) > 0:
                cd = cliffs_delta(m1_scores, m2_scores)
                comparisons.append({
                    "label": f"{_short_model_name(m1)} vs {_short_model_name(m2)} (T1 F1)",
                    "delta": cd["delta"],
                    "magnitude": cd["magnitude"],
                })

    # Also add Task 2 comparisons
    task2_raw = report.get("task2", {}).get("raw", [])
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            m1_scores = np.array([r["structural_mapping_score"]
                                  for r in task2_raw if r["model"] == m1])
            m2_scores = np.array([r["structural_mapping_score"]
                                  for r in task2_raw if r["model"] == m2])

            if len(m1_scores) > 0 and len(m2_scores) > 0:
                cd = cliffs_delta(m1_scores, m2_scores)
                comparisons.append({
                    "label": f"{_short_model_name(m1)} vs {_short_model_name(m2)} (T2 Map)",
                    "delta": cd["delta"],
                    "magnitude": cd["magnitude"],
                })

    return comparisons


def compute_nemenyi(report: dict) -> tuple[dict[str, float], float] | None:
    """Compute Nemenyi post-hoc from Task 1 results.

    Returns (average_ranks dict, critical_difference) or None if < 3 models.
    """
    models = _get_models(report)
    if len(models) < 3:
        return None

    task1_raw = report.get("task1", {}).get("raw", [])
    # Build items x models matrix
    items = sorted(set(
        (r["vignette_id"], r["condition"]) for r in task1_raw
    ))

    matrix = np.zeros((len(items), len(models)))
    for i, (vid, cond) in enumerate(items):
        for j, model in enumerate(models):
            matching = [r["f1"] for r in task1_raw
                        if r["model"] == model and r["vignette_id"] == vid
                        and r["condition"] == cond]
            if matching:
                matrix[i, j] = matching[0]

    try:
        result = nemenyi_posthoc(matrix)
        ranks = {_short_model_name(m): r
                 for m, r in zip(models, result["average_ranks"])}
        return ranks, result["critical_difference"]
    except (ValueError, Exception):
        return None


# ---------------------------------------------------------------------------
# Synthetic data generator for demo mode
# ---------------------------------------------------------------------------

def _generate_demo_data() -> dict:
    """Generate realistic synthetic pilot report for demo/testing."""
    rng = np.random.RandomState(42)
    models = ["openai/gpt-4o", "openai/gpt-4o-mini", "anthropic/claude-sonnet-4-5-20250929"]
    conditions = ["zero_shot", "instructed", "few_shot"]
    domains_t1 = ["healthcare_operations", "urban_transportation", "education_systems"]
    domains_t2 = domains_t1

    # Base performance levels (model-specific)
    base = {
        "openai/gpt-4o": {"t1": 0.55, "t2_map": 0.65, "t2_align": 0.45, "t3": 3.5},
        "openai/gpt-4o-mini": {"t1": 0.35, "t2_map": 0.45, "t2_align": 0.30, "t3": 2.5},
        "anthropic/claude-sonnet-4-5-20250929": {"t1": 0.60, "t2_map": 0.70, "t2_align": 0.50, "t3": 3.8},
    }

    # Condition boosts (Gick & Holyoak pattern)
    cond_boost = {"zero_shot": 0.0, "instructed": 0.10, "few_shot": 0.20}

    # Distance penalties
    dist_penalty = {"near": 0.0, "medium": -0.10, "far": -0.25}

    # Difficulty penalties
    diff_penalty = {"obvious": 0.0, "moderate": -0.15, "subtle": -0.35}

    # Items per task
    vignette_ids = ["healthcare_001", "transportation_001", "education_001"]
    problem_ids = vignette_ids
    item_ids = [f"{v}_synth" for v in vignette_ids]

    # Gold analogy distances per problem
    problem_distances = {
        "healthcare_001": ["near", "medium", "far"],
        "transportation_001": ["near", "medium", "far"],
        "education_001": ["medium", "far", "medium"],
    }

    # Difficulties per vignette
    vignette_difficulties = {
        "healthcare_001": {"obvious": 1, "moderate": 1, "subtle": 0},
        "transportation_001": {"obvious": 1, "moderate": 1, "subtle": 1},
        "education_001": {"obvious": 1, "moderate": 1, "subtle": 1},
    }

    task1_raw = []
    task2_raw = []
    task3_raw = []

    for model in models:
        b = base[model]

        for cond in conditions:
            cb = cond_boost[cond]

            # Task 1
            for vid, dom in zip(vignette_ids, domains_t1):
                f1 = np.clip(b["t1"] + cb + rng.normal(0, 0.05), 0, 1)
                recall = np.clip(f1 + rng.normal(0, 0.03), 0, 1)
                precision = np.clip(f1 - rng.normal(0, 0.02), 0, 1)

                diff_recall = {}
                for diff in ["obvious", "moderate", "subtle"]:
                    if vignette_difficulties[vid].get(diff, 0) > 0:
                        dr = np.clip(recall + diff_penalty[diff] + rng.normal(0, 0.05), 0, 1)
                        diff_recall[diff] = round(float(dr), 4)

                task1_raw.append({
                    "model": model,
                    "vignette_id": vid,
                    "domain": dom,
                    "condition": cond,
                    "recall": round(float(recall), 4),
                    "precision": round(float(precision), 4),
                    "f1": round(float(f1), 4),
                    "problems_found": int(rng.poisson(3)),
                    "false_positive_count": int(rng.poisson(0.5)),
                    "difficulty_recall": diff_recall,
                })

            # Task 2
            for pid, dom in zip(problem_ids, domains_t2):
                distances = problem_distances[pid]
                best_dist = rng.choice(distances)
                dp = dist_penalty[best_dist]

                sms = np.clip(b["t2_map"] + cb + dp + rng.normal(0, 0.08), 0, 1)
                gas = np.clip(b["t2_align"] + cb + dp + rng.normal(0, 0.08), 0, 1)

                task2_raw.append({
                    "model": model,
                    "problem_id": pid,
                    "domain": dom,
                    "condition": cond,
                    "structural_mapping_score": round(float(sms), 4),
                    "relational_language_count": int(rng.poisson(4)),
                    "correspondence_count": int(rng.poisson(2)),
                    "higher_order_count": int(rng.poisson(2)),
                    "gold_alignment_score": round(float(gas), 4),
                    "best_match_analogy_id": f"{pid}_a{rng.randint(1, 4)}",
                    "best_match_distance": best_dist,
                    "all_gold_scores": [],
                })

            # Task 3
            for iid, pid in zip(item_ids, problem_ids):
                spec = np.clip(rng.uniform(0.4, 0.9), 0, 1)

                # Judge scores
                dim_scores = {
                    "structural_leverage": round(float(np.clip(b["t3"] + cb * 5 + rng.normal(0, 0.5), 1, 5)), 1),
                    "specificity": round(float(np.clip(b["t3"] + cb * 5 + rng.normal(0, 0.5) + 0.3, 1, 5)), 1),
                    "novelty": round(float(np.clip(b["t3"] + cb * 5 + rng.normal(0, 0.7) - 0.5, 1, 5)), 1),
                    "feasibility": round(float(np.clip(b["t3"] + cb * 5 + rng.normal(0, 0.4) + 0.2, 1, 5)), 1),
                }
                composite = round(float(np.mean(list(dim_scores.values()))), 2)

                task3_raw.append({
                    "model": model,
                    "item_id": iid,
                    "problem_id": pid,
                    "condition": cond,
                    "word_count": int(rng.uniform(200, 500)),
                    "source_domain_referenced": True,
                    "specificity_score": round(float(spec), 2),
                    "specificity_indicators": {},
                    "overall_pass": True,
                    "judge_scores": {
                        "dimension_scores": dim_scores,
                        "composite_score": composite,
                        "judge_model": "demo/synthetic",
                        "dimension_reasoning": {},
                    },
                })

    # Assemble report using the same structure as run_pilot.py
    from scripts.run_pilot import generate_pilot_report
    report = generate_pilot_report(task1_raw, task2_raw, task3_raw,
                                    Path("demo_output"))
    return report


# ---------------------------------------------------------------------------
# Short model name helper
# ---------------------------------------------------------------------------

def _short_model_name(full_name: str) -> str:
    """Shorten 'openai/gpt-4o' to 'GPT-4o', etc."""
    name_map = {
        "openai/gpt-4o": "GPT-4o",
        "openai/gpt-4o-mini": "GPT-4o-mini",
        "openai/gpt-4-turbo": "GPT-4-Turbo",
        "openai/gpt-3.5-turbo": "GPT-3.5",
        "openai/o1": "o1",
        "openai/o1-mini": "o1-mini",
        "anthropic/claude-opus-4-6": "Claude Opus 4.6",
        "anthropic/claude-sonnet-4-5-20250929": "Claude Sonnet 4.5",
        "anthropic/claude-haiku-4-5-20251001": "Claude Haiku 4.5",
        "google/gemini-2.0-flash": "Gemini 2.0 Flash",
        "google/gemini-2.0-flash-lite": "Gemini 2.0 Flash-Lite",
        "google/gemini-1.5-flash": "Gemini 1.5 Flash",
        "google/gemini-1.5-pro": "Gemini 1.5 Pro",
        "google/gemini-2.5-flash": "Gemini 2.5 Flash",
        "google/gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
        "groq/llama-3.3-70b-versatile": "Llama 3.3 70B",
        "groq/llama-3.1-8b-instant": "Llama 3.1 8B",
        "groq/meta-llama/llama-4-maverick-17b-128e-instruct": "Llama 4 Maverick",
        "groq/meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
        "groq/qwen/qwen3-32b": "Qwen3 32B",
        "groq/openai/gpt-oss-120b": "GPT-OSS 120B",
        "groq/openai/gpt-oss-20b": "GPT-OSS 20B",
        "groq/moonshotai/kimi-k2-instruct": "Kimi K2",
        "groq/moonshotai/kimi-k2-instruct-0905": "Kimi K2",
        "groq/allam-2-7b": "ALLaM-2 7B",
        "openai/dry-run-model": "Dry-Run",
    }
    # Try exact match first
    if full_name in name_map:
        return name_map[full_name]
    # Try partial match
    for key, short in name_map.items():
        if key in full_name or full_name in key:
            return short
    # Fallback: strip provider prefix
    if "/" in full_name:
        return full_name.split("/", 1)[1]
    return full_name


# ---------------------------------------------------------------------------
# Main plot generation pipeline
# ---------------------------------------------------------------------------

def generate_all_plots_from_report(
    report: dict,
    output_dir: Path,
    figures: list[int] | None = None,
) -> list[Path]:
    """Generate all visualization plots from a pilot report.

    Args:
        report: The pilot report dict (from pilot_report.json).
        output_dir: Directory to save figures.
        figures: Optional list of figure numbers to generate.
                 If None, generates all applicable figures.

    Returns:
        List of paths to generated figure files.
    """
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend

    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    models = _get_models(report)

    def should_generate(fig_num: int) -> bool:
        return figures is None or fig_num in figures

    # --- Figure 1: Headline comparison ---
    if should_generate(1):
        print("  Generating Figure 1: Headline Comparison...")
        t1, t2, t3 = reshape_headline_comparison(report)
        if t1:
            path = output_dir / "fig01_headline_comparison.png"
            fig = plot_headline_comparison(t1, t2, t3, path)
            fig.clf()
            generated.append(path)

    # --- Figure 2a: Condition effect (Task 1) ---
    if should_generate(2):
        print("  Generating Figure 2a: Condition Effect (Task 1)...")
        cond_data = reshape_condition_effect(report, "task1")
        if cond_data:
            path = output_dir / "fig02a_condition_effect_task1.png"
            fig = plot_condition_effect(cond_data, "Task 1: Problem Discovery", "F1", path)
            fig.clf()
            generated.append(path)

        print("  Generating Figure 2b: Condition Effect (Task 2)...")
        cond_data = reshape_condition_effect(report, "task2")
        if cond_data:
            path = output_dir / "fig02b_condition_effect_task2.png"
            fig = plot_condition_effect(
                cond_data, "Task 2: Analogical Mapping",
                "Structural Mapping Score", path
            )
            fig.clf()
            generated.append(path)

    # --- Figure 3: Distance vs. performance ---
    if should_generate(3):
        print("  Generating Figure 3: Distance vs. Performance...")
        dist_data = reshape_distance_vs_performance(report)
        if len(dist_data) >= 3:
            path = output_dir / "fig03_distance_vs_performance.png"
            fig = plot_distance_vs_performance(dist_data, path)
            fig.clf()
            generated.append(path)
        else:
            print("    Skipped (need >= 3 data points)")

    # --- Figure 4: Task 3 radar chart ---
    if should_generate(4):
        print("  Generating Figure 4: Task 3 Radar Chart...")
        radar_data = reshape_task3_radar(report)
        if radar_data:
            path = output_dir / "fig04_task3_radar.png"
            fig = plot_task3_radar(radar_data, path)
            fig.clf()
            generated.append(path)
        else:
            print("    Skipped (no judge scores available)")

    # --- Figure 5: Cross-task heatmap ---
    if should_generate(5):
        print("  Generating Figure 5: Cross-Task Heatmap...")
        heatmap_data = reshape_cross_task_heatmap(report)
        if heatmap_data:
            path = output_dir / "fig05_cross_task_heatmap.png"
            fig = plot_cross_task_heatmap(heatmap_data, path)
            fig.clf()
            generated.append(path)

    # --- Figure 6: Difficulty gradient ---
    if should_generate(6):
        print("  Generating Figure 6: Difficulty Gradient...")
        diff_data = reshape_difficulty_gradient(report)
        if diff_data and any(d for d in diff_data.values()):
            path = output_dir / "fig06_difficulty_gradient.png"
            fig = plot_difficulty_gradient(diff_data, path)
            fig.clf()
            generated.append(path)
        else:
            print("    Skipped (no difficulty data)")

    # --- Figure 7: Distance band analysis ---
    if should_generate(7):
        print("  Generating Figure 7: Distance Band Analysis...")
        band_data = reshape_distance_band(report)
        if band_data and any(d for d in band_data.values()):
            path = output_dir / "fig07_distance_band_analysis.png"
            fig = plot_distance_band_analysis(band_data, path)
            fig.clf()
            generated.append(path)
        else:
            print("    Skipped (no distance band data)")

    # --- Figure 8: Inter-rater reliability (synthetic placeholder) ---
    if should_generate(8):
        # Only meaningful with actual multi-judge data
        t3_raw = report.get("task3", {}).get("raw", [])
        judges = set()
        for r in t3_raw:
            js = r.get("judge_scores", {})
            if js:
                judges.add(js.get("judge_model", ""))
        if len(judges) >= 2:
            print("  Generating Figure 8: Inter-Rater Reliability...")
            # Compute per-dimension alpha from judge scores
            alpha_values = _compute_irr_from_report(report)
            if alpha_values:
                path = output_dir / "fig08_interrater_reliability.png"
                fig = plot_interrater_reliability(alpha_values, path)
                fig.clf()
                generated.append(path)
        else:
            print("  Figure 8: Skipped (need >= 2 judges for IRR)")

    # --- Figure 9: Critical difference diagram ---
    if should_generate(9):
        if len(models) >= 3:
            print("  Generating Figure 9: Critical Difference Diagram...")
            nemenyi_result = compute_nemenyi(report)
            if nemenyi_result:
                ranks, cd = nemenyi_result
                path = output_dir / "fig09_critical_difference.png"
                fig = plot_critical_difference_diagram(ranks, cd, path)
                fig.clf()
                generated.append(path)
        else:
            print("  Figure 9: Skipped (need >= 3 models for Nemenyi)")

    # --- Figure 10: Effect size forest plot ---
    if should_generate(10):
        if len(models) >= 2:
            print("  Generating Figure 10: Effect Size Forest Plot...")
            comparisons = compute_effect_sizes(report)
            if comparisons:
                path = output_dir / "fig10_effect_size_forest.png"
                fig = plot_effect_size_forest(comparisons, path)
                fig.clf()
                generated.append(path)
        else:
            print("  Figure 10: Skipped (need >= 2 models)")

    # --- Figure 11: Gick-Holyoak comparison ---
    if should_generate(11):
        print("  Generating Figure 11: Gick-Holyoak Comparison...")
        gh_data = reshape_gick_holyoak(report)
        if gh_data:
            path = output_dir / "fig11_gick_holyoak_comparison.png"
            fig = plot_gick_holyoak_comparison(gh_data, path)
            fig.clf()
            generated.append(path)

    # --- Figure 12: Domain heatmap (Task 1) ---
    if should_generate(12):
        print("  Generating Figure 12a: Domain Heatmap (Task 1)...")
        dom_data = reshape_domain_heatmap(report, "task1")
        if dom_data and any(d for d in dom_data.values()):
            path = output_dir / "fig12a_domain_heatmap_task1.png"
            fig = plot_domain_heatmap(dom_data, "Task 1", "F1", path)
            fig.clf()
            generated.append(path)

        print("  Generating Figure 12b: Domain Heatmap (Task 2)...")
        dom_data = reshape_domain_heatmap(report, "task2")
        if dom_data and any(d for d in dom_data.values()):
            path = output_dir / "fig12b_domain_heatmap_task2.png"
            fig = plot_domain_heatmap(dom_data, "Task 2", "Structural Mapping", path)
            fig.clf()
            generated.append(path)

    # --- Figure 13: Task 3 condition effect with judge scores ---
    if should_generate(13):
        print("  Generating Figure 13: Task 3 Condition Effect...")
        cond_data = reshape_condition_effect(report, "task3")
        if cond_data and any(any(v > 0 for v in d.values()) for d in cond_data.values()):
            path = output_dir / "fig13_condition_effect_task3.png"
            fig = plot_condition_effect(
                cond_data, "Task 3: Generative Synthesis",
                "Judge Composite Score", path
            )
            fig.clf()
            generated.append(path)

    print(f"\n  Generated {len(generated)} figures in {output_dir}")
    for p in generated:
        print(f"    - {p.name} (+ {p.stem}.pdf)")

    return generated


def _compute_irr_from_report(report: dict) -> dict[str, float]:
    """Compute Krippendorff's alpha per dimension from multi-judge data."""
    from analysis.statistical_tests import krippendorff_alpha

    t3_raw = report.get("task3", {}).get("raw", [])

    # Group by item_id + condition
    groups = {}
    for r in t3_raw:
        key = (r.get("item_id"), r.get("condition"))
        js = r.get("judge_scores", {})
        if js and "dimension_scores" in js:
            groups.setdefault(key, []).append(js["dimension_scores"])

    if not groups:
        return {}

    dims = ["structural_leverage", "specificity", "novelty", "feasibility"]
    alpha_values = {}

    for dim in dims:
        # Build raters x items matrix
        items = sorted(groups.keys())
        max_raters = max(len(v) for v in groups.values())

        matrix = np.full((max_raters, len(items)), np.nan)
        for j, item_key in enumerate(items):
            for i, scores in enumerate(groups[item_key]):
                if i < max_raters and dim in scores:
                    matrix[i, j] = scores[dim]

        try:
            result = krippendorff_alpha(matrix, level="ordinal")
            alpha_values[dim] = result["alpha"]
        except (ValueError, Exception):
            pass

    return alpha_values


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate CreativeTransferBench visualization plots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--report", type=str, default=None,
        help="Path to pilot_report.json from run_pilot.py"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Generate demo plots with synthetic data (no report needed)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for figures (default: same dir as report, or ./demo_figures)"
    )
    parser.add_argument(
        "--figures", nargs="+", type=int, default=None,
        help="Specific figure numbers to generate (default: all)"
    )

    args = parser.parse_args()

    if not args.report and not args.demo:
        parser.error("Specify either --report or --demo")

    if args.demo:
        print("Generating demo plots with synthetic data...")
        report = _generate_demo_data()
        output_dir = Path(args.output_dir or "demo_figures")
    else:
        report_path = Path(args.report)
        if not report_path.exists():
            parser.error(f"Report file not found: {report_path}")
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        output_dir = Path(args.output_dir or report_path.parent / "figures")

    print(f"Output directory: {output_dir}")
    print(f"Figures to generate: {args.figures or 'all'}")
    print()

    generated = generate_all_plots_from_report(report, output_dir, args.figures)

    if generated:
        print(f"\nDone! {len(generated)} figures saved to {output_dir}")
    else:
        print("\nNo figures were generated. Check if report has sufficient data.")


if __name__ == "__main__":
    main()
