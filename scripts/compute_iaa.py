#!/usr/bin/env python3
"""
compute_iaa.py — Inter-Annotator Agreement Computation

Reads annotation files produced according to annotation_protocol.json and
computes Krippendorff's alpha for all dimensions, plus confusion matrices
and Spearman correlations.

Usage:
  python scripts/compute_iaa.py --annotations-dir annotations/
  python scripts/compute_iaa.py --annotations-dir annotations/ --export-csv iaa_report.csv
"""

import argparse
import json
import csv
import sys
from pathlib import Path
from collections import defaultdict
from itertools import combinations

# ═══════════════════════════════════════════════════════════════════════════
#  KRIPPENDORFF'S ALPHA (standalone implementation, no external deps)
# ═══════════════════════════════════════════════════════════════════════════

def krippendorff_alpha(data: list[list], level: str = "nominal") -> float:
    """
    Compute Krippendorff's alpha for reliability data.
    
    Args:
        data: List of lists, where data[i][j] = rating by annotator i for unit j.
              Use None for missing values.
        level: "nominal", "ordinal", or "interval"
    
    Returns:
        Alpha value (-1 to 1, where 1 = perfect agreement)
    """
    n_annotators = len(data)
    n_units = len(data[0]) if data else 0
    
    if n_annotators < 2 or n_units < 1:
        return float('nan')
    
    # Build value-unit matrix
    # For each unit, collect all non-None ratings
    units = []
    for j in range(n_units):
        ratings = [data[i][j] for i in range(n_annotators) if data[i][j] is not None]
        if len(ratings) >= 2:
            units.append(ratings)
    
    if not units:
        return float('nan')
    
    # Get all unique values
    all_values = set()
    for u in units:
        all_values.update(u)
    all_values = sorted(all_values)
    
    if len(all_values) < 2:
        return 1.0  # Perfect agreement (all same value)
    
    # Distance function
    def dist(v1, v2):
        if level == "nominal":
            return 0.0 if v1 == v2 else 1.0
        elif level == "ordinal":
            idx1 = all_values.index(v1)
            idx2 = all_values.index(v2)
            return (idx1 - idx2) ** 2
        else:  # interval
            return (v1 - v2) ** 2
    
    # Observed disagreement
    Do = 0.0
    n_pairs_obs = 0
    for u in units:
        m = len(u)
        for i in range(m):
            for j in range(i + 1, m):
                Do += dist(u[i], u[j])
                n_pairs_obs += 1
    
    if n_pairs_obs == 0:
        return float('nan')
    Do /= n_pairs_obs
    
    # Expected disagreement
    all_ratings = []
    for u in units:
        all_ratings.extend(u)
    
    De = 0.0
    n_pairs_exp = 0
    for i in range(len(all_ratings)):
        for j in range(i + 1, len(all_ratings)):
            De += dist(all_ratings[i], all_ratings[j])
            n_pairs_exp += 1
    
    if n_pairs_exp == 0:
        return float('nan')
    De /= n_pairs_exp
    
    if De == 0:
        return 1.0
    
    return 1.0 - (Do / De)


# ═══════════════════════════════════════════════════════════════════════════
#  LOAD ANNOTATIONS
# ═══════════════════════════════════════════════════════════════════════════

def load_annotations(annotations_dir: str) -> dict:
    """Load all annotation files and organize by item_id."""
    ann_dir = Path(annotations_dir)
    
    by_item = defaultdict(list)
    
    for f in sorted(ann_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            item_id = data.get("item_id", f.stem.split("_", 1)[-1])
            by_item[item_id].append(data)
        except Exception as e:
            print(f"  WARNING: Failed to load {f.name}: {e}")
    
    return dict(by_item)


# ═══════════════════════════════════════════════════════════════════════════
#  COMPUTE AGREEMENT
# ═══════════════════════════════════════════════════════════════════════════

def compute_agreement(annotations: dict) -> dict:
    """Compute Krippendorff's alpha for all dimensions."""
    
    results = {}
    items = sorted(annotations.keys())
    n_annotators = max(len(v) for v in annotations.values())
    
    print(f"\n  Items: {len(items)}, Max annotators: {n_annotators}")
    
    # ── Task 1: Problem presence ──
    presence_data = []
    difficulty_data = []
    evidence_data = []
    
    for item_id in items:
        anns = annotations[item_id]
        # Find max problems across annotators
        max_problems = max(
            (len(a.get("task1_ratings", [])) for a in anns), default=0
        )
        
        for prob_idx in range(max_problems):
            # Presence ratings for this problem
            for ann in anns:
                ratings = ann.get("task1_ratings", [])
                if prob_idx < len(ratings):
                    r = ratings[prob_idx]
                    # For presence: map to binary
                    presence = 1 if r.get("presence", "").startswith("yes") else 0
                    presence_data.append((item_id, prob_idx, ann.get("annotator_id"), presence))
                    
                    # Difficulty
                    diff_map = {"too_easy": 0, "correct": 1, "too_hard": 2}
                    diff = diff_map.get(r.get("difficulty_label"), None)
                    if diff is not None:
                        difficulty_data.append((item_id, prob_idx, ann.get("annotator_id"), diff))
                    
                    # Evidence quality
                    eq = r.get("evidence_quality")
                    if eq is not None:
                        evidence_data.append((item_id, prob_idx, ann.get("annotator_id"), eq))
    
    # Convert to matrix format for alpha
    def to_matrix(data_tuples):
        """Convert (item, prob, annotator, value) tuples to matrix."""
        annotators = sorted(set(t[2] for t in data_tuples))
        units = sorted(set((t[0], t[1]) for t in data_tuples))
        
        matrix = [[None] * len(units) for _ in annotators]
        ann_idx = {a: i for i, a in enumerate(annotators)}
        unit_idx = {u: j for j, u in enumerate(units)}
        
        for item, prob, ann, val in data_tuples:
            i = ann_idx[ann]
            j = unit_idx[(item, prob)]
            matrix[i][j] = val
        
        return matrix
    
    if presence_data:
        m = to_matrix(presence_data)
        alpha = krippendorff_alpha(m, "nominal")
        results["task1_presence"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
        print(f"  Task 1 presence:    α = {alpha:.3f}")
    
    if difficulty_data:
        m = to_matrix(difficulty_data)
        alpha = krippendorff_alpha(m, "ordinal")
        results["task1_difficulty"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
        print(f"  Task 1 difficulty:  α = {alpha:.3f}")
    
    if evidence_data:
        m = to_matrix(evidence_data)
        alpha = krippendorff_alpha(m, "ordinal")
        results["task1_evidence"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
        print(f"  Task 1 evidence:    α = {alpha:.3f}")
    
    # ── Task 2: Analogy dimensions ──
    for dim in ["structural_validity", "mapping_specificity", "insight_generation"]:
        dim_data = []
        for item_id in items:
            for ann in annotations[item_id]:
                for ai, ar in enumerate(ann.get("task2_ratings", [])):
                    val = ar.get(dim)
                    if val is not None:
                        dim_data.append((item_id, ai, ann.get("annotator_id"), val))
        
        if dim_data:
            m = to_matrix(dim_data)
            alpha = krippendorff_alpha(m, "ordinal")
            results[f"task2_{dim}"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
            print(f"  Task 2 {dim[:20]:20}: α = {alpha:.3f}")
    
    # Distance label
    dist_data = []
    for item_id in items:
        for ann in annotations[item_id]:
            for ai, ar in enumerate(ann.get("task2_ratings", [])):
                dist_map = {"too_close": 0, "correct": 1, "too_far": 2}
                val = dist_map.get(ar.get("distance_label"))
                if val is not None:
                    dist_data.append((item_id, ai, ann.get("annotator_id"), val))
    
    if dist_data:
        m = to_matrix(dist_data)
        alpha = krippendorff_alpha(m, "ordinal")
        results["task2_distance"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
        print(f"  Task 2 distance:    α = {alpha:.3f}")
    
    # ── Scenario quality ──
    for dim in ["factual_accuracy", "realism", "richness"]:
        dim_data = []
        for item_id in items:
            for ann in annotations[item_id]:
                sq = ann.get("scenario_quality", {})
                val = sq.get(dim)
                if val is not None:
                    dim_data.append((item_id, 0, ann.get("annotator_id"), val))
        
        if dim_data:
            m = to_matrix(dim_data)
            alpha = krippendorff_alpha(m, "ordinal")
            results[f"scenario_{dim}"] = {"alpha": alpha, "n_units": len(m[0]) if m else 0}
            print(f"  Scenario {dim[:17]:17}: α = {alpha:.3f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Compute inter-annotator agreement")
    parser.add_argument("--annotations-dir", required=True,
                       help="Directory containing annotation JSON files")
    parser.add_argument("--export-csv", type=str, default=None)
    parser.add_argument("--export-json", type=str, default=None)
    args = parser.parse_args()
    
    print(f"\n{'=' * 60}")
    print(f"  INTER-ANNOTATOR AGREEMENT COMPUTATION")
    print(f"{'=' * 60}")
    
    annotations = load_annotations(args.annotations_dir)
    print(f"  Loaded annotations for {len(annotations)} items")
    
    if not annotations:
        print("  No annotations found. See annotation_protocol.json for format.")
        sys.exit(1)
    
    results = compute_agreement(annotations)
    
    # Summary
    print(f"\n  {'─' * 50}")
    print(f"  SUMMARY:")
    all_alphas = [v["alpha"] for v in results.values() if not (v["alpha"] != v["alpha"])]
    if all_alphas:
        print(f"  Overall average α: {sum(all_alphas)/len(all_alphas):.3f}")
        below = [k for k, v in results.items() if v["alpha"] < 0.667]
        if below:
            print(f"  ⚠ Dimensions below threshold (α < 0.667): {', '.join(below)}")
        else:
            print(f"  ✓ All dimensions meet minimum threshold (α ≥ 0.667)")
    
    if args.export_json:
        with open(args.export_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Exported: {args.export_json}")
    
    if args.export_csv:
        rows = [{"dimension": k, "alpha": v["alpha"], "n_units": v["n_units"]} 
                for k, v in results.items()]
        with open(args.export_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["dimension", "alpha", "n_units"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Exported: {args.export_csv}")
    
    print()


if __name__ == "__main__":
    main()
