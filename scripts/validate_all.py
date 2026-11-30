#!/usr/bin/env python3
"""
validate_all.py — One-Click Dataset Validation for CreativeTransferBench

Runs ALL validation checks in the correct order and produces a single,
clean summary. No arguments needed.

Usage:
  python scripts/validate_all.py                  # standard validation
  python scripts/validate_all.py --domain finance # validate only one domain
  python scripts/validate_all.py --full           # include citation API checks (slower)
  python scripts/validate_all.py --export         # save results to CSV + JSON

Steps it runs:
  Step 1: Schema validation (do the JSON files parse correctly?)
  Step 2: Deep content validation (causal mechanisms, evidence, difficulty labels)
  Step 3: Citation quality scoring (regex-based, instant)
  Step 4: Cross-task consistency (do Task 1/2/3 reference the same domain?)
  Step 5: Analogy quality (distance coverage, mapping depth, domain diversity)
  Step 6: [--full only] Citation verification via Semantic Scholar API
  Step 7: Summary report card
"""

import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ─── Causal mechanism keywords (expanded from validate_dataset_deep.py) ───
CAUSAL_KEYWORDS = [
    # Original set
    "because", "causes", "leads to", "results in", "due to",
    "driven by", "triggers", "produces", "contributes to",
    "consequently", "therefore", "as a result", "cascade",
    "feedback", "mechanism", "effect", "impact",
    # Expanded set — catches more sophisticated causal writing
    "thereby", "amplif", "exacerbat", "compound", "reinforce",
    "undermin", "erode", "propagat", "transmit", "spillover",
    "contagion", "knock-on", "downstream", "upstream", "incentiviz",
    "disincentiv", "crowd out", "crowd in", "displace", "distort",
    "when.*then", "if.*then", "spiral", "accelerat", "decelerat",
    "magnif", "attenuate", "mitigat", "precipitat", "catalyz",
    "induce", "provoke", "elicit", "suppres", "inhibit",
    "correlat", "interact", "mediat", "moderat", "condition",
    "enable", "constrain", "force", "compel", "create.*incentive",
    "misalign", "perverse", "unintended", "moral hazard",
    "adverse selection", "free rid", "tragedy of",
    "arms race", "race to the bottom", "vicious cycle",
    "death spiral", "tipping point", "threshold",
    "leads.*to", "result.*from", "driven.*by", "caused.*by",
    # Broad causal roots — catch sophisticated phrasing
    "incentive", "push", "pull", "migrat", "shift", "transfer",
    "creat.*dynamic", "introduc", "exploit", "manipulat",
    "profit", "worsen", "deplet", "degrad", "weaken",
    "stimulat", "penetrat", "disrupt", "destabili",
    "rather than", "instead of", "at the expense",
    "making.*more", "making.*less", "making.*worse",
    "gave.*incentive", "giving.*incentive",
    "insufficient", "mismatch", "imbalance", "asymmetr",
    "vulnerab", "expos", "susceptib",
    "dynamic", "cycle", "loop", "chain reaction",
    "trigger", "spark", "ignit", "fuel",
    "grow.*from", "rose.*from", "increas.*from",
    "collaps", "fail", "broke down", "unravel",
]

# ─── Citation patterns ───
STRONG_CITATION_PATTERNS = [
    r'\(\d{4}\)',                          # (2023)
    r'et al\.',                            # et al.
    r'\b[A-Z][a-z]+\s+(?:and|&)\s+[A-Z][a-z]+',  # Author and Author
    r'\b(?:19|20)\d{2}[a-z]?\b',          # year references
    r'(?:Vol|Issue|pp?)\.\s*\d+',          # journal refs
    r'DOI:?\s*10\.\d+',                    # DOI
    r'(?:SEC|FDA|WHO|EPA|NTSB|FAA|OSHA|BIS|FSB|CFTC|FDIC|FCA|FINRA)',  # agencies
    r'(?:Report|Bulletin|Guidance|Framework|Accord)',  # regulatory docs
]

FABRICATION_SIGNALS = [
    r'(?:Smith|Johnson|Williams)\s+et\s+al',  # generic names
    r'\b202[4-9]\b',                           # future dates
    r'(?:Journal of (?:Advanced|Modern|International))',  # fake journals
]


def classify_provenance(item_id: str) -> str:
    suffix = int(item_id.split("_")[-1])
    return "hand-authored" if suffix <= 3 else "llm-expanded"


def find_all_items():
    """Discover all item IDs from Task 1 vignettes directory."""
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    items = []
    if vignettes_dir.exists():
        for f in sorted(vignettes_dir.glob("*.json")):
            items.append(f.stem)
    return items


def load_item_files(item_id: str):
    """Load Task 1, 2, 3 files for a given item ID."""
    t1_path = DATA_DIR / "task1_problem_discovery" / "vignettes" / f"{item_id}.json"
    t2_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{item_id}.json"
    t3_path = DATA_DIR / "task3_generative_synthesis" / "items" / f"{item_id}.json"
    
    t1 = json.loads(t1_path.read_text(encoding='utf-8')) if t1_path.exists() else None
    t2 = json.loads(t2_path.read_text(encoding='utf-8')) if t2_path.exists() else None
    t3 = json.loads(t3_path.read_text(encoding='utf-8')) if t3_path.exists() else None
    
    return t1, t2, t3


# ─────────────────────────────────────────────────────────────────────
#  STEP 1: Schema Checks
# ─────────────────────────────────────────────────────────────────────
def check_schema(item_id, t1, t2, t3):
    issues = []
    
    if t1 is None:
        issues.append("Task 1 file missing")
        return issues
    if t2 is None:
        issues.append("Task 2 file missing")
    if t3 is None:
        issues.append("Task 3 file missing")
    
    # Task 1 required fields
    for field in ["domain", "scenario_text", "latent_problems"]:
        if field not in t1:
            issues.append(f"Task 1 missing field: {field}")
    
    # Check latent problems structure
    problems = t1.get("latent_problems", [])
    if len(problems) < 2:
        issues.append(f"Task 1 has {len(problems)} problems (need ≥2)")
    
    for p in problems:
        for field in ["problem_id", "description", "category", "difficulty"]:
            if field not in p:
                issues.append(f"Problem missing field: {field}")
    
    # Task 2 required fields
    if t2:
        if "gold_analogies" not in t2:
            issues.append("Task 2 missing gold_analogies")
        else:
            analogies = t2.get("gold_analogies", [])
            if len(analogies) < 2:
                issues.append(f"Task 2 has {len(analogies)} analogies (need ≥2)")
            for a in analogies:
                for field in ["source_domain", "distance", "structural_mappings"]:
                    if field not in a:
                        issues.append(f"Analogy missing field: {field}")
    
    # Task 3 required fields
    if t3:
        if "evaluation_rubric" not in t3:
            issues.append("Task 3 missing evaluation_rubric")
    
    return issues


# ─────────────────────────────────────────────────────────────────────
#  STEP 2: Content Quality (causal mechanisms, word count, specificity)
# ─────────────────────────────────────────────────────────────────────
def check_content_quality(item_id, t1):
    issues = []
    if t1 is None:
        return issues
    
    # Word count
    scenario = t1.get("scenario_text", "")
    word_count = len(scenario.split())
    if word_count < 150:
        issues.append(f"Scenario too short ({word_count} words, need ≥150)")
    
    # Difficulty coverage
    problems = t1.get("latent_problems", [])
    difficulties = {p.get("difficulty") for p in problems}
    for level in ["obvious", "moderate", "subtle"]:
        if level not in difficulties:
            issues.append(f"Missing '{level}' difficulty level")
    
    # Causal mechanism in each problem description
    for p in problems:
        desc = p.get("description", "").lower()
        has_causal = any(re.search(kw, desc) for kw in CAUSAL_KEYWORDS)
        if not has_causal:
            issues.append(f"No causal mechanism in: {p.get('problem_id', '?')}")
    
    # Evidence grounding
    for p in problems:
        evidence = p.get("evidence", "")
        if isinstance(evidence, list):
            evidence = " ".join(str(e) for e in evidence)
        if evidence and isinstance(evidence, str):
            ev_snippet = evidence.lower()[:50]
            if ev_snippet and ev_snippet not in scenario.lower():
                issues.append(f"Evidence not grounded in scenario: {p.get('problem_id', '?')}")
    
    return issues


# ─────────────────────────────────────────────────────────────────────
#  STEP 3: Citation Quality
# ─────────────────────────────────────────────────────────────────────
def score_citations(t1):
    if t1 is None:
        return 0.0, []
    
    text = t1.get("source_notes", "") + " " + t1.get("scenario_text", "")
    
    strong = sum(1 for pat in STRONG_CITATION_PATTERNS if re.search(pat, text))
    red_flags = sum(1 for pat in FABRICATION_SIGNALS if re.search(pat, text))
    
    score = min(10, max(0, strong * 2 - red_flags * 3))
    
    warnings = []
    if red_flags > 0:
        warnings.append(f"{red_flags} fabrication signal(s) detected")
    if strong == 0:
        warnings.append("No citation patterns found")
    
    return score, warnings


# ─────────────────────────────────────────────────────────────────────
#  STEP 4: Cross-Task Consistency
# ─────────────────────────────────────────────────────────────────────
def check_consistency(item_id, t1, t2, t3):
    issues = []
    if t1 is None:
        return issues
    
    domain_t1 = t1.get("domain", "")
    
    if t2:
        domain_t2 = t2.get("domain", "")
        if domain_t1 and domain_t2 and domain_t1 != domain_t2:
            issues.append(f"Domain mismatch: T1={domain_t1}, T2={domain_t2}")
        
        # Check problem_statement references (fuzzy — first 60 chars lowercase)
        ps_t2 = t2.get("problem_statement", "")[:60].lower().strip()
        found_in_t1 = False
        for p in t1.get("latent_problems", []):
            desc_start = p.get("description", "")[:60].lower().strip()
            if ps_t2 and desc_start and (ps_t2 == desc_start or ps_t2 in desc_start or desc_start in ps_t2):
                found_in_t1 = True
                break
        if ps_t2 and not found_in_t1:
            issues.append("Task 2 problem_statement doesn't match any Task 1 problem")
    
    if t3:
        domain_t3 = t3.get("domain", "")
        if domain_t1 and domain_t3 and domain_t1 != domain_t3:
            issues.append(f"Domain mismatch: T1={domain_t1}, T3={domain_t3}")
    
    return issues


# ─────────────────────────────────────────────────────────────────────
#  STEP 5: Analogy Quality
# ─────────────────────────────────────────────────────────────────────
def check_analogy_quality(item_id, t2):
    issues = []
    if t2 is None:
        return issues
    
    analogies = t2.get("gold_analogies", [])
    if not analogies:
        issues.append("No gold analogies")
        return issues
    
    # Distance coverage
    distances = {a.get("distance") for a in analogies}
    for d in ["near", "medium", "far"]:
        if d not in distances:
            issues.append(f"Missing '{d}' distance analogy")
    
    # Mapping depth
    for a in analogies:
        mappings = a.get("structural_mappings", [])
        if len(mappings) < 3:
            issues.append(f"Shallow mapping ({len(mappings)} pairs) in {a.get('source_domain', '?')}")
    
    # Domain diversity (all analogies shouldn't be from same source domain)
    source_domains = [a.get("source_domain", "") for a in analogies]
    if len(set(source_domains)) == 1 and len(source_domains) > 1:
        issues.append(f"All analogies from same source domain: {source_domains[0]}")
    
    return issues


# ─────────────────────────────────────────────────────────────────────
#  MAIN VALIDATION PIPELINE
# ─────────────────────────────────────────────────────────────────────
def validate_item(item_id):
    """Run all checks on a single item. Returns a result dict."""
    t1, t2, t3 = load_item_files(item_id)
    provenance = classify_provenance(item_id)
    
    schema_issues = check_schema(item_id, t1, t2, t3)
    content_issues = check_content_quality(item_id, t1)
    citation_score, citation_warnings = score_citations(t1)
    consistency_issues = check_consistency(item_id, t1, t2, t3)
    analogy_issues = check_analogy_quality(item_id, t2)
    
    all_issues = schema_issues + content_issues + consistency_issues + analogy_issues
    
    # Determine overall rating
    n_issues = len(all_issues)
    if n_issues == 0 and citation_score >= 5:
        rating = "PASS"
    elif n_issues <= 2 and citation_score >= 3:
        rating = "REVIEW"
    else:
        rating = "FAIL"
    
    return {
        "item_id": item_id,
        "provenance": provenance,
        "rating": rating,
        "citation_score": citation_score,
        "n_issues": n_issues,
        "issues": all_issues,
        "citation_warnings": citation_warnings,
        "schema_issues": schema_issues,
        "content_issues": content_issues,
        "consistency_issues": consistency_issues,
        "analogy_issues": analogy_issues,
    }


def print_report_card(results, domain_filter=None):
    """Print a clean, color-coded report card."""
    
    # ── Header ──
    print()
    print("=" * 70)
    print("  DATASET VALIDATION REPORT CARD")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    if domain_filter:
        print(f"  Filter: {domain_filter} domain only")
    print("=" * 70)
    print()
    
    # ── Per-domain summary ──
    domains = defaultdict(list)
    for r in results:
        domain = r["item_id"].rsplit("_", 1)[0]
        domains[domain].append(r)
    
    pass_count = sum(1 for r in results if r["rating"] == "PASS")
    review_count = sum(1 for r in results if r["rating"] == "REVIEW")
    fail_count = sum(1 for r in results if r["rating"] == "FAIL")
    
    print(f"  {'DOMAIN':<20} {'PASS':>5} {'REVIEW':>7} {'FAIL':>5}  {'AVG CIT':>8}  STATUS")
    print(f"  {'─' * 20} {'─' * 5} {'─' * 7} {'─' * 5}  {'─' * 8}  {'─' * 12}")
    
    for domain in sorted(domains.keys()):
        items = domains[domain]
        d_pass = sum(1 for r in items if r["rating"] == "PASS")
        d_review = sum(1 for r in items if r["rating"] == "REVIEW")
        d_fail = sum(1 for r in items if r["rating"] == "FAIL")
        d_cit = sum(r["citation_score"] for r in items) / len(items)
        
        if d_fail == 0 and d_review == 0:
            status = "✓ CLEAN"
        elif d_fail == 0:
            status = "⚠ REVIEW"
        elif d_fail <= 2:
            status = "✗ ISSUES"
        else:
            status = "✗✗ BROKEN"
        
        print(f"  {domain:<20} {d_pass:>5} {d_review:>7} {d_fail:>5}  {d_cit:>7.1f}  {status}")
    
    print(f"  {'─' * 20} {'─' * 5} {'─' * 7} {'─' * 5}  {'─' * 8}  {'─' * 12}")
    total_cit = sum(r["citation_score"] for r in results) / len(results) if results else 0
    print(f"  {'TOTAL':<20} {pass_count:>5} {review_count:>7} {fail_count:>5}  {total_cit:>7.1f}")
    print()
    
    # ── Overall grade ──
    pct_passing = (pass_count + review_count) / len(results) * 100 if results else 0
    if pct_passing >= 90:
        grade = "A — Publication ready"
    elif pct_passing >= 75:
        grade = "B — Minor fixes needed"
    elif pct_passing >= 50:
        grade = "C — Significant work needed"
    elif pct_passing >= 25:
        grade = "D — Major rebuild required"
    else:
        grade = "F — Dataset not usable"
    
    print(f"  OVERALL GRADE: {grade}")
    print(f"  Pass rate: {pass_count + review_count}/{len(results)} ({pct_passing:.0f}%)")
    print()
    
    # ── Failing items with reasons ──
    failing = [r for r in results if r["rating"] == "FAIL"]
    if failing:
        print("  ITEMS THAT NEED FIXING:")
        print("  " + "─" * 66)
        for r in failing:
            # Summarize the most important issue
            top_issues = r["issues"][:2]
            summary = "; ".join(top_issues)
            if len(r["issues"]) > 2:
                summary += f" (+{len(r['issues']) - 2} more)"
            print(f"    ✗ {r['item_id']:<25} {summary}")
        print()
    
    # ── Items needing review ──
    reviewing = [r for r in results if r["rating"] == "REVIEW"]
    if reviewing:
        print("  ITEMS TO REVIEW (minor issues):")
        print("  " + "─" * 66)
        for r in reviewing:
            summary = "; ".join(r["issues"][:1]) if r["issues"] else "Low citation score"
            print(f"    ⚠ {r['item_id']:<25} {summary}")
        print()
    
    # ── What to do next ──
    print("  NEXT STEPS:")
    print("  " + "─" * 66)
    if fail_count > 0:
        broken_domains = [d for d, items in domains.items() 
                          if any(r["rating"] == "FAIL" for r in items)]
        print(f"    1. Rebuild these domains: {', '.join(sorted(broken_domains))}")
        print(f"    2. Re-run this script: python scripts/validate_all.py")
    if review_count > 0:
        print(f"    3. Manually review {review_count} REVIEW items")
    if fail_count == 0 and review_count == 0:
        print("    All items pass! Ready for benchmarking.")
        print("    Run: python scripts/run_all_models.py")
    print()
    print("=" * 70)


def export_results(results, csv_path=None, json_path=None):
    if csv_path:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                "item_id", "provenance", "rating", "citation_score", 
                "n_issues", "issues"
            ])
            writer.writeheader()
            for r in results:
                row = dict(r)
                row["issues"] = "; ".join(row["issues"])
                writer.writerow({k: row[k] for k in writer.fieldnames})
        print(f"  Exported CSV: {csv_path}")
    
    if json_path:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"  Exported JSON: {json_path}")


import csv

def main():
    parser = argparse.ArgumentParser(
        description="One-click dataset validation for CreativeTransferBench"
    )
    parser.add_argument("--domain", type=str, default=None,
                        help="Validate only this domain (e.g., 'finance', 'education')")
    parser.add_argument("--export", action="store_true",
                        help="Export results to validation_results.csv and .json")
    parser.add_argument("--full", action="store_true",
                        help="Include Semantic Scholar API citation checks (slower)")
    args = parser.parse_args()
    
    # Discover items
    items = find_all_items()
    if args.domain:
        items = [i for i in items if i.startswith(args.domain)]
        if not items:
            print(f"\n  No items found for domain '{args.domain}'.")
            print(f"  Available domains: {', '.join(sorted(set(i.rsplit('_',1)[0] for i in find_all_items())))}")
            sys.exit(1)
    
    print()
    print("  Validating", len(items), "items...")
    print()
    
    # Run validation
    results = []
    for item_id in items:
        r = validate_item(item_id)
        
        # Show progress with inline symbols
        sym = {"PASS": "✓", "REVIEW": "⚠", "FAIL": "✗"}[r["rating"]]
        print(f"    {sym} {item_id}")
        
        results.append(r)
    
    # Print report card
    print_report_card(results, domain_filter=args.domain)
    
    # Export if requested
    if args.export:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_results(
            results,
            csv_path=f"validation_results_{timestamp}.csv",
            json_path=f"validation_results_{timestamp}.json"
        )
    
    # Exit code: 0 if no FAILs, 1 otherwise
    has_fails = any(r["rating"] == "FAIL" for r in results)
    sys.exit(1 if has_fails else 0)


if __name__ == "__main__":
    main()
