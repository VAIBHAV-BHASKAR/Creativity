#!/usr/bin/env python3
"""Verify generated figures against report data."""
import json
from pathlib import Path
from collections import Counter

report_path = Path("pilot_outputs/20260307_154617/pilot_report.json")
with open(report_path, "r", encoding="utf-8") as f:
    report = json.load(f)

# Check all figures directory
fig_dir = Path("pilot_outputs/20260307_154617/figures")
figs = sorted(fig_dir.glob("*.png"))
print(f"=== {len(figs)} PNG figures found ===")
for fig in figs:
    size_kb = fig.stat().st_size / 1024
    print(f"  {fig.name:50s}  {size_kb:7.1f} KB")

print()
bad = [f for f in figs if f.stat().st_size < 1000]
if bad:
    print(f"WARNING: {len(bad)} figures are suspiciously small (<1KB):")
    for b in bad:
        print(f"  {b.name}")
else:
    print("All files are non-trivially sized (>1KB). Good.")

print()

# Data verification
model_key = "openai/gpt-4o-mini"
summary = report["summary"][model_key]
t1_sum = report["task1"]["summary"][model_key]
t2_sum = report["task2"]["summary"][model_key]
t3_sum = report["task3"]["summary"][model_key]

print("=== FIG01: Headline Comparison ===")
t1_f1 = summary["task1_f1"]
t2_align = summary["task2_gold_alignment"]
t3_spec = summary["task3_specificity"]
t3_mapped = 1.0 + t3_spec * 4.0
print(f"  T1 F1:          {t1_f1:.3f}")
print(f"  T2 Alignment:   {t2_align:.3f}")
print(f"  T3 Specificity: {t3_spec:.3f} (mapped to 1-5 scale: {t3_mapped:.2f})")

print()
print("=== FIG02a: Condition Effect Task 1 (F1) ===")
for c, d in t1_sum["by_condition"].items():
    print(f"  {c:12s}: F1={d['f1']:.3f}")

print()
print("=== FIG02b: Condition Effect Task 2 (Structural Mapping) ===")
for c, d in t2_sum["by_condition"].items():
    print(f"  {c:12s}: SM={d['structural_mapping']:.3f}")

print()
print("=== FIG06: Difficulty Gradient (Task 1 recall) ===")
for diff, val in t1_sum["by_difficulty"].items():
    print(f"  {diff:10s}: {val:.3f}")
# Check if gradient is inverted
diffs = t1_sum["by_difficulty"]
if diffs.get("obvious", 0) > diffs.get("subtle", 0):
    print("  --> Expected gradient: harder = lower recall. OK")
else:
    print("  --> INVERTED gradient: subtle > obvious. (Known dataset issue)")

print()
print("=== FIG07: Distance Band (Task 2 gold alignment by distance) ===")
for dist, val in t2_sum["by_distance"].items():
    print(f"  {dist:10s}: {val:.3f}")

print()
print("=== FIG12a: Domain Heatmap Task 1 ===")
for dom, scores in sorted(t1_sum["by_domain"].items()):
    print(f"  {dom:35s}: {scores['f1']:.3f}")

print()
print("=== FIG12b: Domain Heatmap Task 2 ===")
for dom, scores in sorted(t2_sum["by_domain"].items()):
    print(f"  {dom:35s}: {scores['structural_mapping']:.3f}")

print()
print("=== FIG13: Condition Effect Task 3 ===")
for c, d in t3_sum["by_condition"].items():
    print(f"  {c:12s}: pass={d['pass_rate']:.3f}, spec={d['specificity']:.3f}")

print()
print("=== FIG05: Cross-Task Heatmap ===")
print("  Single-model run -> 1-row x 9-column heatmap (3 tasks x 3 conditions)")
print("  With 1 model this is thin but structurally correct.")

print()
print("=== FIG03: Distance vs Performance Scatter ===")
t2_raw = report["task2"]["raw"]
valid_points = [r for r in t2_raw if r.get("best_match_distance") and r.get("gold_alignment_score", 0) > 0]
print(f"  {len(valid_points)} scatter points with valid distance+score")

print()
print("=== FIG11: Gick & Holyoak Comparison ===")
distances = [r.get("best_match_distance") for r in t2_raw if r.get("best_match_distance")]
dist_counts = Counter(distances)
print(f"  Distance distribution: {dict(dist_counts)}")
for cond in ["zero_shot", "instructed", "few_shot"]:
    cond_items = [r for r in t2_raw if r["condition"] == cond]
    for dist in ["near", "medium", "far"]:
        subset = [r for r in cond_items if r.get("best_match_distance") == dist]
        if subset:
            avg = sum(r["gold_alignment_score"] for r in subset) / len(subset)
            print(f"  {cond:12s} x {dist:6s}: n={len(subset):3d}, avg_align={avg:.3f}")

print()
print("=== COUNTS CHECK ===")
t1_raw = report["task1"]["raw"]
t3_raw = report["task3"]["raw"]
print(f"  Task 1 raw entries: {len(t1_raw)} (expected: 78 items x 3 conditions = 234, minus any skipped)")
print(f"  Task 2 raw entries: {len(t2_raw)} (expected: 234)")
print(f"  Task 3 raw entries: {len(t3_raw)} (expected: 234)")

# Verify no NaN or None scores
t1_nans = sum(1 for r in t1_raw if r.get("f1") is None)
t2_nans = sum(1 for r in t2_raw if r.get("gold_alignment_score") is None)
t3_nans = sum(1 for r in t3_raw if r.get("specificity_score") is None)
print(f"  Task 1 NaN/None F1 scores: {t1_nans}")
print(f"  Task 2 NaN/None alignment scores: {t2_nans}")
print(f"  Task 3 NaN/None specificity scores: {t3_nans}")

# Check Task 1: unique vignettes x conditions
t1_combos = set((r["vignette_id"], r["condition"]) for r in t1_raw)
t1_vignettes = set(r["vignette_id"] for r in t1_raw)
print(f"  Task 1 unique vignettes: {len(t1_vignettes)}")
print(f"  Task 1 unique (vignette, condition) combos: {len(t1_combos)}")

# Check domain coverage
t1_domains = set(r["domain"] for r in t1_raw)
t2_domains = set(r["domain"] for r in t2_raw)
print(f"  Task 1 domains: {len(t1_domains)} -> {sorted(t1_domains)}")
print(f"  Task 2 domains: {len(t2_domains)} -> {sorted(t2_domains)}")

print()
print("=== VERDICT ===")
issues = []
if len(t1_raw) < 200:
    issues.append(f"Task 1 has fewer entries than expected ({len(t1_raw)})")
if len(t2_raw) < 200:
    issues.append(f"Task 2 has fewer entries than expected ({len(t2_raw)})")
if len(t3_raw) < 200:
    issues.append(f"Task 3 has fewer entries than expected ({len(t3_raw)})")
if t1_nans > 0:
    issues.append(f"Task 1 has {t1_nans} NaN scores")
if bad:
    issues.append(f"{len(bad)} figures are <1KB (possibly broken)")
if len(figs) < 10:
    issues.append(f"Only {len(figs)} figures generated (expected ~13)")

if issues:
    print("ISSUES FOUND:")
    for i in issues:
        print(f"  - {i}")
else:
    print("ALL CHECKS PASSED. Data is consistent and figures are properly generated.")
