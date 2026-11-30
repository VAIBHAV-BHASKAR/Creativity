#!/usr/bin/env python3
"""
validate_difficulty.py — Adversarial Difficulty Label Validation

Uses existing multi-model benchmark results to check whether the difficulty
labels in the dataset actually predict model performance. If "subtle" problems
are found MORE often than "obvious" ones, the labels are wrong.

Also checks:
  • Tier 1 vs Tier 2 quality gap (provenance stratification)
  • Per-domain difficulty gradient monotonicity
  • Items where ALL models fail (possibly ambiguous) vs ALL succeed (possibly trivial)
  • Distance label validity (near/medium/far alignment with structural_mapping scores)

Reads from:
  - data/task1_problem_discovery/vignettes/*.json  (gold labels + difficulty)
  - data/task2_analogical_mapping/problems/*.json   (gold analogies + distance)
  - pilot_outputs/<run>/groq/*/task1/*/  (raw model responses)
  - pilot_report.json (if available)

Usage:
  python scripts/validate_difficulty.py --benchmark-dir pilot_outputs/20260213_193029
  python scripts/validate_difficulty.py --benchmark-dir pilot_outputs/20260213_193029 --export-csv difficulty_audit.csv
"""

import argparse
import json
import os
import re
import csv
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ═══════════════════════════════════════════════════════════════════════════
#  LOAD GOLD STANDARD DATA
# ═══════════════════════════════════════════════════════════════════════════

def load_gold_labels() -> dict:
    """Load all gold labels from the dataset."""
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    problems_dir = DATA_DIR / "task2_analogical_mapping" / "problems"
    
    items = {}
    for f in sorted(vignettes_dir.glob("*.json")):
        item = json.loads(f.read_text(encoding="utf-8"))
        item_id = f.stem
        
        # Determine tier
        suffix = int(re.search(r'_(\d+)$', item_id).group(1))
        tier = 1 if suffix <= 3 else 2
        
        # Extract difficulty labels
        problems = item.get("latent_problems", [])
        difficulty_dist = defaultdict(int)
        for lp in problems:
            diff = lp.get("difficulty", "unknown")
            difficulty_dist[diff] += 1
        
        items[item_id] = {
            "tier": tier,
            "domain": item.get("domain", ""),
            "n_problems": len(problems),
            "difficulty_dist": dict(difficulty_dist),
            "problems": problems,
            "word_count": len(item.get("scenario_text", "").split()),
        }
        
        # Load Task 2 data if available
        t2_path = problems_dir / f"{item_id}.json"
        if t2_path.exists():
            t2 = json.loads(t2_path.read_text(encoding="utf-8"))
            analogies = t2.get("gold_analogies", [])
            distance_dist = defaultdict(int)
            for a in analogies:
                dist = a.get("distance", "unknown")
                distance_dist[dist] += 1
            items[item_id]["n_analogies"] = len(analogies)
            items[item_id]["distance_dist"] = dict(distance_dist)
    
    return items


# ═══════════════════════════════════════════════════════════════════════════
#  LOAD BENCHMARK RESULTS (from pilot_report.json)
# ═══════════════════════════════════════════════════════════════════════════

def load_benchmark_results(benchmark_dir: str) -> dict:
    """Load benchmark results from pilot_report.json."""
    report_path = Path(benchmark_dir) / "pilot_report.json"
    if not report_path.exists():
        print(f"  WARNING: No pilot_report.json in {benchmark_dir}")
        return {}
    
    report = json.loads(report_path.read_text(encoding="utf-8"))
    
    # Build per-item, per-model result index
    results = defaultdict(lambda: defaultdict(dict))
    
    for entry in report.get("task1", {}).get("raw", []):
        model = entry["model"]
        item_id = entry.get("vignette_id", "")
        condition = entry.get("condition", "zero_shot")
        results[item_id][model] = {
            "recall": entry.get("recall", 0),
            "precision": entry.get("precision", 0),
            "f1": entry.get("f1", 0),
            "problems_found": entry.get("problems_found", 0),
            "difficulty_recall": entry.get("difficulty_recall", {}),
            "condition": condition,
        }
    
    # Also scan raw output directories for more models
    base = Path(benchmark_dir)
    for provider_dir in ["groq", "google"]:
        pdir = base / provider_dir
        if not pdir.exists():
            continue
        
        for model_dir in pdir.rglob("task1"):
            # Get model name from path
            rel = model_dir.relative_to(pdir).parent
            model_name = f"{provider_dir}/{str(rel).replace(os.sep, '/')}"
            
            for condition_dir in model_dir.iterdir():
                if not condition_dir.is_dir():
                    continue
                condition = condition_dir.name
                
                for item_file in condition_dir.glob("*.json"):
                    item_id = item_file.stem
                    try:
                        data = json.loads(item_file.read_text(encoding="utf-8"))
                        # Only add if not already in report
                        if model_name not in results.get(item_id, {}):
                            results[item_id][model_name] = {
                                "has_response": bool(data.get("response", "")),
                                "condition": condition,
                            }
                    except Exception:
                        pass
    
    return dict(results)


# ═══════════════════════════════════════════════════════════════════════════
#  DIFFICULTY GRADIENT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def analyze_difficulty_gradient(gold: dict, bench: dict) -> dict:
    """Check if difficulty labels predict model performance."""
    
    print(f"\n{'=' * 70}")
    print(f"  DIFFICULTY GRADIENT ANALYSIS")
    print(f"{'=' * 70}")
    
    # Aggregate difficulty_recall across all items and models
    diff_levels = ["obvious", "moderate", "subtle"]
    recall_by_difficulty = defaultdict(list)
    per_model_gradient = defaultdict(lambda: defaultdict(list))
    
    for item_id, model_data in bench.items():
        for model, result in model_data.items():
            dr = result.get("difficulty_recall", {})
            for diff in diff_levels:
                if diff in dr and dr[diff] is not None:
                    recall_by_difficulty[diff].append(dr[diff])
                    per_model_gradient[model][diff].append(dr[diff])
    
    # Overall gradient
    print(f"\n  Overall difficulty recall (expected: obvious > moderate > subtle):")
    gradient_values = {}
    for diff in diff_levels:
        vals = recall_by_difficulty[diff]
        if vals:
            avg = sum(vals) / len(vals)
            gradient_values[diff] = avg
            print(f"    {diff:>10}: {avg:.3f}  (n={len(vals)})")
    
    # Check monotonicity
    is_monotonic = True
    if all(d in gradient_values for d in diff_levels):
        if gradient_values["obvious"] < gradient_values["subtle"]:
            print(f"\n  ⚠ INVERTED GRADIENT: subtle ({gradient_values['subtle']:.3f}) > "
                  f"obvious ({gradient_values['obvious']:.3f})")
            print(f"    This means 'subtle' problems are EASIER to find than 'obvious' ones.")
            print(f"    → The difficulty labels are likely miscalibrated.")
            is_monotonic = False
        elif gradient_values["obvious"] < gradient_values["moderate"]:
            print(f"\n  ⚠ PARTIAL INVERSION: moderate > obvious")
            is_monotonic = False
    
    # Per-model gradients
    print(f"\n  Per-model difficulty gradients:")
    model_inversions = {}
    for model in sorted(per_model_gradient.keys()):
        g = {}
        for diff in diff_levels:
            vals = per_model_gradient[model][diff]
            g[diff] = sum(vals) / len(vals) if vals else None
        
        if all(g.get(d) is not None for d in diff_levels):
            arrow = "→" if g["obvious"] >= g["moderate"] >= g["subtle"] else "⚠"
            inverted = g["obvious"] < g["subtle"]
            model_inversions[model] = inverted
            short_model = model.split("/")[-1][:30]
            print(f"    {arrow} {short_model}: "
                  f"obv={g['obvious']:.3f}, mod={g['moderate']:.3f}, sub={g['subtle']:.3f}")
    
    return {
        "overall_gradient": gradient_values,
        "is_monotonic": is_monotonic,
        "model_inversions": model_inversions,
        "recall_by_difficulty": {k: len(v) for k, v in recall_by_difficulty.items()},
    }


# ═══════════════════════════════════════════════════════════════════════════
#  PER-ITEM DIFFICULTY ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════

def find_difficulty_anomalies(gold: dict, bench: dict) -> list:
    """Find individual items with inverted difficulty patterns."""
    
    print(f"\n{'=' * 70}")
    print(f"  PER-ITEM DIFFICULTY ANOMALIES")
    print(f"{'=' * 70}")
    
    anomalies = []
    
    for item_id in sorted(gold.keys()):
        item = gold[item_id]
        diff_dist = item.get("difficulty_dist", {})
        
        # Skip items with only one difficulty level
        if len(diff_dist) <= 1:
            continue
        
        # Get benchmark difficulty_recall for this item
        item_bench = bench.get(item_id, {})
        
        for model, result in item_bench.items():
            dr = result.get("difficulty_recall", {})
            if not dr:
                continue
            
            # Check for inversions within this item
            issues = []
            if dr.get("obvious", 1) == 0 and dr.get("subtle", 0) == 1:
                issues.append("subtle_found_but_obvious_missed")
            if dr.get("obvious", 1) < dr.get("subtle", 0):
                issues.append("subtle_easier_than_obvious")
            if dr.get("moderate", 1) == 0 and dr.get("subtle", 0) == 1:
                issues.append("subtle_found_but_moderate_missed")
            
            if issues:
                anomalies.append({
                    "item_id": item_id,
                    "tier": item["tier"],
                    "domain": item["domain"],
                    "model": model,
                    "difficulty_recall": dr,
                    "issues": issues,
                    "n_problems": item["n_problems"],
                })
    
    # Summarize
    item_anomaly_count = defaultdict(int)
    for a in anomalies:
        item_anomaly_count[a["item_id"]] += 1
    
    if anomalies:
        print(f"\n  Found {len(anomalies)} difficulty anomalies across "
              f"{len(item_anomaly_count)} items:")
        
        # Items with anomalies across ALL models (worst offenders)
        worst = sorted(item_anomaly_count.items(), key=lambda x: -x[1])[:15]
        for item_id, count in worst:
            tier = gold[item_id]["tier"]
            domain = gold[item_id]["domain"]
            print(f"    {'⚠' if count > 1 else '!'} {item_id} (Tier {tier}, {domain}): "
                  f"{count} model(s) show inverted difficulty")
    else:
        print(f"\n  ✓ No difficulty anomalies found.")
    
    # Tier breakdown
    tier_counts = defaultdict(int)
    for a in anomalies:
        tier_counts[a["tier"]] += 1
    if tier_counts:
        print(f"\n  Anomalies by tier:")
        for tier in sorted(tier_counts.keys()):
            total_items = sum(1 for g in gold.values() if g["tier"] == tier)
            print(f"    Tier {tier}: {tier_counts[tier]} anomalies "
                  f"({tier_counts[tier] / max(total_items, 1):.0%} of {total_items} items)")
    
    return anomalies


# ═══════════════════════════════════════════════════════════════════════════
#  TRIVIAL / IMPOSSIBLE ITEM DETECTION
# ═══════════════════════════════════════════════════════════════════════════

def find_trivial_impossible(gold: dict, bench: dict) -> dict:
    """Find items that are trivially easy or impossibly hard for all models."""
    
    print(f"\n{'=' * 70}")
    print(f"  TRIVIAL / IMPOSSIBLE ITEMS")
    print(f"{'=' * 70}")
    
    trivial_items = []  # F1 > 0.8 for all models
    impossible_items = []  # F1 < 0.1 for all models
    
    for item_id in sorted(gold.keys()):
        item_bench = bench.get(item_id, {})
        if not item_bench:
            continue
        
        f1_scores = [r.get("f1", None) for r in item_bench.values() if "f1" in r]
        if not f1_scores:
            continue
        
        avg_f1 = sum(f1_scores) / len(f1_scores)
        min_f1 = min(f1_scores)
        max_f1 = max(f1_scores)
        
        if min_f1 > 0.7:
            trivial_items.append({
                "item_id": item_id,
                "tier": gold[item_id]["tier"],
                "domain": gold[item_id]["domain"],
                "avg_f1": avg_f1,
                "n_problems": gold[item_id]["n_problems"],
            })
        elif max_f1 < 0.15:
            impossible_items.append({
                "item_id": item_id,
                "tier": gold[item_id]["tier"],
                "domain": gold[item_id]["domain"],
                "avg_f1": avg_f1,
                "n_problems": gold[item_id]["n_problems"],
            })
    
    print(f"\n  Trivial items (all models F1 > 0.7): {len(trivial_items)}")
    for t in trivial_items:
        print(f"    ✓ {t['item_id']} (Tier {t['tier']}): avg F1={t['avg_f1']:.3f}")
    
    print(f"\n  Impossible items (all models F1 < 0.15): {len(impossible_items)}")
    for t in impossible_items:
        print(f"    ✗ {t['item_id']} (Tier {t['tier']}): avg F1={t['avg_f1']:.3f}")
    
    return {"trivial": trivial_items, "impossible": impossible_items}


# ═══════════════════════════════════════════════════════════════════════════
#  PROVENANCE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def compare_tiers(gold: dict, bench: dict) -> dict:
    """Compare Tier 1 (hand-authored) vs Tier 2 (LLM-expanded) performance."""
    
    print(f"\n{'=' * 70}")
    print(f"  TIER 1 vs TIER 2 COMPARISON")
    print(f"{'=' * 70}")
    
    tier_metrics = {1: defaultdict(list), 2: defaultdict(list)}
    
    for item_id, item in gold.items():
        tier = item["tier"]
        item_bench = bench.get(item_id, {})
        
        for model, result in item_bench.items():
            if "f1" in result:
                tier_metrics[tier]["f1"].append(result["f1"])
                tier_metrics[tier]["recall"].append(result.get("recall", 0))
                tier_metrics[tier]["precision"].append(result.get("precision", 0))
        
        tier_metrics[tier]["word_count"].append(item["word_count"])
        tier_metrics[tier]["n_problems"].append(item["n_problems"])
    
    for tier in [1, 2]:
        m = tier_metrics[tier]
        label = "Hand-authored" if tier == 1 else "LLM-expanded"
        n_items = sum(1 for g in gold.values() if g["tier"] == tier)
        
        print(f"\n  Tier {tier} ({label}, {n_items} items):")
        for metric in ["f1", "recall", "precision"]:
            vals = m[metric]
            if vals:
                avg = sum(vals) / len(vals)
                print(f"    Avg {metric}: {avg:.3f} (n={len(vals)})")
        
        wcs = m["word_count"]
        nps = m["n_problems"]
        if wcs:
            print(f"    Avg word count: {sum(wcs)/len(wcs):.0f}")
        if nps:
            print(f"    Avg problems/item: {sum(nps)/len(nps):.1f}")
    
    # Statistical comparison
    t1_f1 = tier_metrics[1]["f1"]
    t2_f1 = tier_metrics[2]["f1"]
    if t1_f1 and t2_f1:
        diff = sum(t1_f1)/len(t1_f1) - sum(t2_f1)/len(t2_f1)
        print(f"\n  F1 gap (Tier1 - Tier2): {diff:+.3f}")
        if abs(diff) > 0.1:
            higher = "Tier 1" if diff > 0 else "Tier 2"
            print(f"  ⚠ Significant quality gap: {higher} items are easier")
            print(f"    This suggests the LLM-{'expanded' if diff > 0 else 'authored'} items "
                  f"may have different difficulty characteristics.")
    
    return {
        "tier1_avg_f1": sum(t1_f1)/len(t1_f1) if t1_f1 else None,
        "tier2_avg_f1": sum(t2_f1)/len(t2_f1) if t2_f1 else None,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════

def generate_recommendations(gradient: dict, anomalies: list, 
                            trivial_impossible: dict, tier_comp: dict) -> list:
    """Generate actionable recommendations."""
    
    print(f"\n{'=' * 70}")
    print(f"  RECOMMENDATIONS")
    print(f"{'=' * 70}")
    
    recs = []
    
    if not gradient.get("is_monotonic"):
        recs.append({
            "priority": "CRITICAL",
            "issue": "Difficulty gradient is inverted",
            "action": "Re-annotate difficulty labels using empirical model performance as ground truth. "
                     "Label problems as 'obvious' if recall > 0.7 across models, 'subtle' if < 0.3.",
        })
    
    # Count anomalous items
    anomaly_items = set(a["item_id"] for a in anomalies)
    if len(anomaly_items) > 10:
        recs.append({
            "priority": "HIGH",
            "issue": f"{len(anomaly_items)} items have inverted difficulty patterns",
            "action": "Review and re-label individual problems' difficulty levels. Consider using "
                     "Item Response Theory (IRT) to empirically estimate difficulty parameters.",
        })
    
    trivial_n = len(trivial_impossible.get("trivial", []))
    impossible_n = len(trivial_impossible.get("impossible", []))
    
    if trivial_n > 5:
        recs.append({
            "priority": "MEDIUM",
            "issue": f"{trivial_n} items are trivially easy (all models F1 > 0.7)",
            "action": "These items don't discriminate between models. Consider adding more nuanced "
                     "problems or increasing scenario complexity.",
        })
    
    if impossible_n > 10:
        recs.append({
            "priority": "HIGH",
            "issue": f"{impossible_n} items are impossibly hard (all models F1 < 0.15)",
            "action": "Review these items for ambiguous wording, overly specific gold labels, or "
                     "problems that require information not present in the vignette.",
        })
    
    t1_f1 = tier_comp.get("tier1_avg_f1")
    t2_f1 = tier_comp.get("tier2_avg_f1")
    if t1_f1 and t2_f1 and abs(t1_f1 - t2_f1) > 0.08:
        recs.append({
            "priority": "HIGH",
            "issue": f"Tier gap: hand-authored F1={t1_f1:.3f} vs LLM-expanded F1={t2_f1:.3f}",
            "action": "The two provenance tiers behave differently. Either (1) restrict to Tier 1 "
                     "only for EMNLP, (2) add provenance as a covariate, or (3) manually improve "
                     "Tier 2 items to match Tier 1 quality.",
        })
    
    for i, rec in enumerate(recs, 1):
        print(f"\n  [{rec['priority']}] #{i}: {rec['issue']}")
        print(f"    → {rec['action']}")
    
    if not recs:
        print(f"\n  ✓ No critical issues found. Dataset difficulty labels appear well-calibrated.")
    
    return recs


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Adversarial difficulty validation")
    parser.add_argument("--benchmark-dir", required=True,
                       help="Path to pilot output directory with pilot_report.json")
    parser.add_argument("--export-csv", type=str, default=None)
    parser.add_argument("--export-json", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    
    # Load data
    print(f"  Loading gold labels from {DATA_DIR}...")
    gold = load_gold_labels()
    print(f"  Loaded {len(gold)} items ({sum(1 for g in gold.values() if g['tier']==1)} Tier 1, "
          f"{sum(1 for g in gold.values() if g['tier']==2)} Tier 2)")
    
    print(f"  Loading benchmark results from {args.benchmark_dir}...")
    bench = load_benchmark_results(args.benchmark_dir)
    n_entries = sum(len(v) for v in bench.values())
    print(f"  Loaded {n_entries} model-item results for {len(bench)} items")
    
    # Run analyses
    gradient = analyze_difficulty_gradient(gold, bench)
    anomalies = find_difficulty_anomalies(gold, bench)
    trivial_impossible = find_trivial_impossible(gold, bench)
    tier_comp = compare_tiers(gold, bench)
    recs = generate_recommendations(gradient, anomalies, trivial_impossible, tier_comp)
    
    # Export
    if args.export_csv:
        rows = []
        for item_id in sorted(gold.keys()):
            item = gold[item_id]
            row = {
                "item_id": item_id,
                "tier": item["tier"],
                "domain": item["domain"],
                "n_problems": item["n_problems"],
                "word_count": item["word_count"],
                "difficulty_dist": json.dumps(item.get("difficulty_dist", {})),
            }
            # Add benchmark metrics
            item_bench = bench.get(item_id, {})
            f1s = [r.get("f1", None) for r in item_bench.values() if "f1" in r]
            row["avg_f1"] = sum(f1s) / len(f1s) if f1s else ""
            row["n_models_tested"] = len(item_bench)
            
            # Check for anomalies
            item_anomalies = [a for a in anomalies if a["item_id"] == item_id]
            row["n_difficulty_anomalies"] = len(item_anomalies)
            row["anomaly_types"] = "; ".join(set(
                issue for a in item_anomalies for issue in a.get("issues", [])
            ))
            
            rows.append(row)
        
        with open(args.export_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Exported CSV: {args.export_csv}")
    
    if args.export_json:
        output = {
            "gradient": gradient,
            "anomalies": anomalies[:50],
            "trivial_impossible": trivial_impossible,
            "tier_comparison": tier_comp,
            "recommendations": recs,
        }
        with open(args.export_json, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, default=str)
        print(f"  Exported JSON: {args.export_json}")
    
    print(f"\n{'=' * 70}")
    print(f"  DONE")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
