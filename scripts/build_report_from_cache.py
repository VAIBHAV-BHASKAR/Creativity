#!/usr/bin/env python3
"""Build a pilot report and plots from cached API response files.

Reads existing output JSON files from a previous (possibly incomplete) run,
re-runs automated metrics on each response, and generates the pilot report
and visualization plots.

Usage:
    python scripts/build_report_from_cache.py --run-dir pilot_outputs/20260212_171039
    python scripts/build_report_from_cache.py --run-dir pilot_outputs/20260212_171039 --generate-plots
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.task1_metrics import (
    false_positive_detector,
    semantic_match_score,
)
from src.evaluation.task2_metrics import (
    domain_distance_score,
    gold_alignment_score,
    structural_mapping_detector,
)
from src.evaluation.task3_metrics import basic_quality_filters
from src.loader import load_all


CONDITIONS = ["zero_shot", "instructed", "few_shot"]


def discover_outputs(run_dir: Path) -> dict[str, list[Path]]:
    """Discover all output JSON files grouped by task."""
    tasks = {"task1": [], "task2": [], "task3": []}
    for task_name in tasks:
        pattern = f"**/{task_name}/**/*.json"
        tasks[task_name] = sorted(run_dir.glob(pattern))
    return tasks


def rebuild_task1_results(files: list[Path], data) -> list[dict]:
    """Re-run Task 1 metrics on cached responses."""
    results = []
    vignette_map = {v.vignette_id: v for v in data.task1_vignettes}

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            cached = json.load(f)

        item_id = cached["item_id"]
        model = cached["model"]
        condition = cached["condition"]
        response = cached["response"]

        vignette = vignette_map.get(item_id)
        if not vignette:
            print(f"  WARNING: No vignette data for {item_id}, skipping")
            continue

        print(f"  Task 1 | {model} | {condition:12s} | {item_id}")

        # Parse response into predicted problems
        predicted = [
            p.strip()
            for p in response.split("\n\n")
            if len(p.strip()) > 30
        ]

        match_scores = semantic_match_score(predicted, vignette.latent_problems)
        fp_flags = false_positive_detector(predicted, vignette.scenario_text)

        # Per-difficulty recall
        difficulty_recall = {}
        for diff in ["obvious", "moderate", "subtle"]:
            gold_diff = [lp for lp in vignette.latent_problems
                         if lp.difficulty == diff]
            if gold_diff:
                diff_match = semantic_match_score(predicted, gold_diff)
                difficulty_recall[diff] = diff_match["recall"]

        results.append({
            "model": model,
            "vignette_id": item_id,
            "domain": vignette.domain,
            "condition": condition,
            "recall": match_scores["recall"],
            "precision": match_scores["precision"],
            "f1": match_scores["f1"],
            "problems_found": len(predicted),
            "false_positive_count": sum(fp_flags),
            "difficulty_recall": difficulty_recall,
        })

    return results


def rebuild_task2_results(files: list[Path], data) -> list[dict]:
    """Re-run Task 2 metrics on cached responses."""
    results = []
    problem_map = {p.problem_id: p for p in data.task2_problems}

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            cached = json.load(f)

        item_id = cached["item_id"]
        model = cached["model"]
        condition = cached["condition"]
        response = cached["response"]

        problem = problem_map.get(item_id)
        if not problem:
            print(f"  WARNING: No problem data for {item_id}, skipping")
            continue

        print(f"  Task 2 | {model} | {condition:12s} | {item_id}")

        mapping_score = structural_mapping_detector(response)
        alignment = gold_alignment_score(response, problem.gold_analogies)

        results.append({
            "model": model,
            "problem_id": item_id,
            "domain": problem.domain,
            "condition": condition,
            "structural_mapping_score": mapping_score["score"],
            "relational_language_count": mapping_score["relational_language_count"],
            "correspondence_count": mapping_score["correspondence_count"],
            "higher_order_count": mapping_score["higher_order_count"],
            "gold_alignment_score": alignment["best_match_score"],
            "best_match_analogy_id": alignment["best_match_analogy_id"],
            "best_match_distance": alignment["best_match_distance"],
            "all_gold_scores": alignment["all_scores"],
        })

    return results


def rebuild_task3_results(files: list[Path], data) -> list[dict]:
    """Re-run Task 3 metrics on cached responses."""
    results = []
    item_map = {it.item_id: it for it in data.task3_items}

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            cached = json.load(f)

        item_id = cached["item_id"]
        model = cached["model"]
        condition = cached["condition"]
        response = cached["response"]

        item = item_map.get(item_id)
        if not item:
            print(f"  WARNING: No item data for {item_id}, skipping")
            continue

        print(f"  Task 3 | {model} | {condition:12s} | {item_id}")

        quality = basic_quality_filters(
            response, item.gold_mapping.source_domain
        )

        results.append({
            "model": model,
            "item_id": item_id,
            "problem_id": item.problem_id,
            "condition": condition,
            "word_count": quality["word_count"],
            "source_domain_referenced": quality["source_domain_referenced"],
            "specificity_score": quality["specificity_score"],
            "specificity_indicators": quality["specificity_indicators"],
            "overall_pass": quality["overall_pass"],
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Build pilot report from cached API responses"
    )
    parser.add_argument(
        "--run-dir", type=str, required=True,
        help="Path to the run output directory containing cached JSON files"
    )
    parser.add_argument(
        "--generate-plots", action="store_true",
        help="Generate visualization plots after building the report"
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"ERROR: Directory does not exist: {run_dir}")
        sys.exit(1)

    # Discover output files
    print("Discovering cached outputs...")
    outputs = discover_outputs(run_dir)
    for task, files in outputs.items():
        print(f"  {task}: {len(files)} files")

    if not any(outputs.values()):
        print("ERROR: No output files found!")
        sys.exit(1)

    # Load benchmark data
    print("\nLoading benchmark data...")
    data = load_all()
    print(f"  Loaded: {data.summary()}")

    # Rebuild results with metrics
    print("\n--- Rebuilding Task 1 metrics ---")
    task1_results = rebuild_task1_results(outputs["task1"], data)

    print("\n--- Rebuilding Task 2 metrics ---")
    task2_results = rebuild_task2_results(outputs["task2"], data)

    print("\n--- Rebuilding Task 3 metrics ---")
    task3_results = rebuild_task3_results(outputs["task3"], data)

    # Generate report using the same function from run_pilot
    from scripts.run_pilot import generate_pilot_report, print_pilot_summary

    report = generate_pilot_report(
        task1_results, task2_results, task3_results, run_dir
    )
    print_pilot_summary(report)

    # Generate plots
    if args.generate_plots:
        print("\nGenerating visualization plots...")
        try:
            from scripts.generate_plots import generate_all_plots_from_report
            fig_dir = run_dir / "figures"
            generate_all_plots_from_report(report, fig_dir)
            print(f"\nPlots saved to: {fig_dir}")
        except Exception as e:
            print(f"Error generating plots: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nDone. All outputs in: {run_dir}")


if __name__ == "__main__":
    main()
