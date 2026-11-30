#!/usr/bin/env python3
"""
validate_dataset_deep.py — Deep Validation Pipeline for CreativeTransferBench

Goes far beyond schema checks. Performs:
  1. Provenance classification (hand-authored vs LLM-expanded)
  2. Citation verifiability scoring
  3. Latent problem quality analysis
  4. Cross-task consistency checks
  5. Difficulty label validation against benchmark results
  6. Analogy quality metrics (specificity, diversity)
  7. Generates a validation report with per-item scores

Usage:
  python scripts/validate_dataset_deep.py
  python scripts/validate_dataset_deep.py --with-benchmark pilot_outputs/20260213_193029/pilot_report.json
  python scripts/validate_dataset_deep.py --export-csv validation_report.csv
"""

import argparse
import json
import re
import sys
import csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# ── Known hand-authored item IDs (from DOMAIN_SOURCES in build_dataset.py) ─
# Items _001 through _003 per domain have hand-authored seeds with real citations.
# Items _004 through _006 were LLM-expanded from title-only seeds.
HAND_AUTHORED_SUFFIX = {"001", "002", "003"}


# ═══════════════════════════════════════════════════════════════════════════
#  1. PROVENANCE CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════

def classify_provenance(item_id: str) -> str:
    """Classify item as 'hand-authored' or 'llm-expanded' based on ID suffix."""
    suffix = item_id.split("_")[-1]
    return "hand-authored" if suffix in HAND_AUTHORED_SUFFIX else "llm-expanded"


# ═══════════════════════════════════════════════════════════════════════════
#  2. CITATION VERIFIABILITY SCORING
# ═══════════════════════════════════════════════════════════════════════════

# Patterns that indicate a real, verifiable citation
STRONG_CITATION_PATTERNS = [
    r'\b\d{4}\b',                              # Year (e.g., 2021)
    r'\b(?:et al\.?)',                          # "et al."
    r'\b(?:NREL|FERC|NERC|SEC|CFTC|FAO|WHO|USDOT|EIA|BIS|FSB|CAISO|BMWi|ERCOT)\b',  # Agency acronyms
    r'\b(?:Journal|Annals|Review|Report|Quarterly|Bulletin)\b',  # Publication types
    r'\b(?:doi|DOI|arXiv|PMID|ISBN)\b',        # Formal identifiers
    r'(?:Vol|Volume|Issue|pp?\.)\s*\d',         # Volume/page references
    r'\bdata\b',                                # "data" (usually "XYZ data")
    r'(?:Technical Report|Working Paper|Staff Report)',
]

WEAK_CITATION_PATTERNS = [
    r'\b(?:report|study|research|analysis|survey|statistics)\b',  # Generic references
    r'\b(?:according to|based on|grounded in)\b',
]

# Patterns suggesting fabricated/vague citations
FABRICATION_SIGNALS = [
    r'plausible citation',
    r'(?:generic|general)\s+(?:source|reference)',
    r'assumed|hypothetical|illustrative',
]


def score_citation_quality(source_notes: str) -> dict:
    """Score the verifiability of a source_notes field.
    
    Returns:
        dict with 'score' (0-10), 'strong_matches', 'weak_matches', 'red_flags'
    """
    if not source_notes or len(source_notes.strip()) < 10:
        return {"score": 0, "strong_matches": [], "weak_matches": [], "red_flags": ["empty/trivial source_notes"]}
    
    strong = []
    for pat in STRONG_CITATION_PATTERNS:
        matches = re.findall(pat, source_notes, re.IGNORECASE)
        strong.extend(matches)
    
    weak = []
    for pat in WEAK_CITATION_PATTERNS:
        matches = re.findall(pat, source_notes, re.IGNORECASE)
        weak.extend(matches)
    
    red_flags = []
    for pat in FABRICATION_SIGNALS:
        matches = re.findall(pat, source_notes, re.IGNORECASE)
        red_flags.extend(matches)
    
    # Score: strong matches are worth 2, weak 0.5, red flags -3
    raw_score = len(strong) * 2 + len(weak) * 0.5 - len(red_flags) * 3
    score = max(0, min(10, raw_score))
    
    return {
        "score": round(score, 1),
        "strong_matches": strong[:10],
        "weak_matches": weak[:5],
        "red_flags": red_flags,
        "source_notes_length": len(source_notes)
    }


def score_evidence_quality(latent_problems: list, scenario_text: str = "") -> dict:
    """Score how well evidence fields are substantiated.
    
    Checks:
    - Evidence strings actually appear in the scenario text
    - Evidence is specific (contains numbers, proper nouns)
    - Evidence-to-problem link is meaningful (not generic)
    """
    results = []
    
    for lp in latent_problems:
        evidence_list = lp.get("evidence", [])
        desc = lp.get("description", "")
        difficulty = lp.get("difficulty", "unknown")
        
        evidence_in_text = 0
        evidence_specific = 0
        
        for ev in evidence_list:
            # Check if evidence substring appears in scenario
            if scenario_text and ev.lower()[:50] in scenario_text.lower():
                evidence_in_text += 1
            # Check specificity: contains numbers or proper nouns
            if re.search(r'\d+\.?\d*\s*%|\$[\d,]+|\d{4}|[A-Z][a-z]+\s[A-Z]', ev):
                evidence_specific += 1
        
        total_ev = max(len(evidence_list), 1)
        results.append({
            "problem_id": lp.get("problem_id", "unknown"),
            "difficulty": difficulty,
            "n_evidence": len(evidence_list),
            "pct_in_text": round(evidence_in_text / total_ev, 2),
            "pct_specific": round(evidence_specific / total_ev, 2),
            "desc_length": len(desc),
            "desc_has_mechanism": bool(re.search(
                r'because|leads to|creates|results in|drives|causes|triggers|produces',
                desc, re.IGNORECASE
            )),
        })
    
    # Aggregate
    avg_in_text = sum(r["pct_in_text"] for r in results) / max(len(results), 1)
    avg_specific = sum(r["pct_specific"] for r in results) / max(len(results), 1)
    avg_mechanism = sum(1 for r in results if r["desc_has_mechanism"]) / max(len(results), 1)
    
    return {
        "per_problem": results,
        "avg_evidence_in_text": round(avg_in_text, 2),
        "avg_evidence_specificity": round(avg_specific, 2),
        "avg_has_causal_mechanism": round(avg_mechanism, 2),
        "overall_score": round((avg_in_text * 3 + avg_specific * 4 + avg_mechanism * 3), 1)
    }


# ═══════════════════════════════════════════════════════════════════════════
#  3. ANALOGY QUALITY METRICS
# ═══════════════════════════════════════════════════════════════════════════

def score_analogy_quality(gold_analogies: list) -> dict:
    """Score the quality of cross-domain analogies.
    
    Checks:
    - Domain diversity (are near/medium/far from different domains?)
    - Mapping specificity (are structural_mappings concrete?)
    - LLM-generated flag (documented_source)
    - Explanation depth
    """
    if not gold_analogies:
        return {"score": 0, "n_analogies": 0, "issues": ["no analogies"]}
    
    domains_used = set()
    distances = set()
    n_llm_generated = 0
    mapping_depths = []
    issues = []
    
    for a in gold_analogies:
        domains_used.add(a.get("source_domain", "unknown"))
        distances.add(a.get("distance", "unknown"))
        
        doc_source = a.get("documented_source", "")
        if "LLM-generated" in doc_source:
            n_llm_generated += 1
        
        mappings = a.get("structural_mappings", [])
        mapping_depths.append(len(mappings))
        
        # Check mapping quality
        for m in mappings:
            explanation = m.get("explanation", "")
            if len(explanation) < 20:
                issues.append(f"Shallow mapping explanation in {a.get('analogy_id', '?')}")
    
    # Score components
    domain_diversity = min(len(domains_used) / 3, 1.0)  # Want 3 different domains
    distance_coverage = len(distances.intersection({"near", "medium", "far"})) / 3
    provenance_penalty = n_llm_generated / max(len(gold_analogies), 1)
    avg_mapping_depth = sum(mapping_depths) / max(len(mapping_depths), 1)
    depth_score = min(avg_mapping_depth / 3, 1.0)  # Want >=3 mappings per analogy
    
    overall = (domain_diversity * 2 + distance_coverage * 3 + 
               (1 - provenance_penalty) * 3 + depth_score * 2) 
    
    return {
        "score": round(overall, 1),
        "n_analogies": len(gold_analogies),
        "domain_diversity": round(domain_diversity, 2),
        "distance_coverage": round(distance_coverage, 2),
        "n_llm_generated": n_llm_generated,
        "avg_mappings_per_analogy": round(sum(mapping_depths) / max(len(mapping_depths), 1), 1),
        "issues": issues[:5]
    }


# ═══════════════════════════════════════════════════════════════════════════
#  4. CROSS-TASK CONSISTENCY
# ═══════════════════════════════════════════════════════════════════════════

def check_cross_task_consistency(item_id: str) -> dict:
    """Verify that Task 1, 2, 3 items for the same ID are internally consistent."""
    issues = []
    
    t1_path = DATA_DIR / "task1_problem_discovery" / "vignettes" / f"{item_id}.json"
    t2_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{item_id}.json"
    t3_path = DATA_DIR / "task3_generative_synthesis" / "items" / f"{item_id}.json"
    
    t1 = json.loads(t1_path.read_text(encoding='utf-8')) if t1_path.exists() else None
    t2 = json.loads(t2_path.read_text(encoding='utf-8')) if t2_path.exists() else None
    t3 = json.loads(t3_path.read_text(encoding='utf-8')) if t3_path.exists() else None
    
    if not all([t1, t2, t3]):
        missing = []
        if not t1: missing.append("Task1")
        if not t2: missing.append("Task2")
        if not t3: missing.append("Task3")
        issues.append(f"Missing: {', '.join(missing)}")
        return {"consistent": False, "issues": issues}
    
    # Check domain consistency
    t1_domain = t1.get("domain", "")
    t2_domain = t2.get("domain", "")
    if t1_domain != t2_domain:
        issues.append(f"Domain mismatch: T1={t1_domain}, T2={t2_domain}")
    
    # Check that T3's problem_statement matches T2's
    t2_stmt = t2.get("problem_statement", "")
    t3_stmt = t3.get("problem_statement", "")
    if t2_stmt and t3_stmt and t2_stmt[:100] != t3_stmt[:100]:
        issues.append("T3 problem_statement doesn't match T2")
    
    # Check that T3's gold_mapping references a valid T2 analogy
    t3_mapping = t3.get("gold_mapping", {})
    t3_source_domain = t3_mapping.get("source_domain", "")
    t2_analogy_domains = [a.get("source_domain", "") for a in t2.get("gold_analogies", [])]
    if t3_source_domain and t3_source_domain not in t2_analogy_domains:
        issues.append(f"T3 gold_mapping source_domain '{t3_source_domain}' not in T2 analogies")
    
    return {
        "consistent": len(issues) == 0,
        "issues": issues
    }


# ═══════════════════════════════════════════════════════════════════════════
#  5. DIFFICULTY LABEL VALIDATION (against benchmark results)
# ═══════════════════════════════════════════════════════════════════════════

def validate_difficulty_labels(report_path: str) -> dict:
    """
    Use actual benchmark results to check if difficulty labels are valid.
    
    If 'subtle' problems have HIGHER recall than 'obvious' ones consistently,
    the difficulty labels are likely wrong.
    """
    with open(report_path) as f:
        report = json.load(f)
    
    # Collect per-difficulty recall across models
    difficulty_recall = defaultdict(lambda: defaultdict(list))  # {difficulty: {model: [recalls]}}
    
    task1_results = report.get("results", {}).get("task1", {})
    
    # The report structure may vary — try to extract per-item difficulty info
    # We need to cross-reference with the actual item data
    per_item_results = {}
    for model_key, model_data in task1_results.items():
        if isinstance(model_data, dict) and "items" in model_data:
            per_item_results[model_key] = model_data["items"]
    
    # Load actual item difficulty labels
    item_difficulties = {}  # {item_id: {problem_id: difficulty}}
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    for f in vignettes_dir.glob("*.json"):
        item = json.loads(f.read_text(encoding='utf-8'))
        item_id = item.get("vignette_id", f.stem)
        item_difficulties[item_id] = {}
        for lp in item.get("latent_problems", []):
            item_difficulties[item_id][lp.get("problem_id", "")] = lp.get("difficulty", "unknown")
    
    # Aggregate from report's condition breakdowns if available
    condition_data = report.get("analysis", {}).get("difficulty_gradient", {}) or {}
    
    inversions = []
    model_gradients = {}
    
    for model_key, diff_data in condition_data.items():
        if isinstance(diff_data, dict):
            obvious = diff_data.get("obvious", 0)
            moderate = diff_data.get("moderate", 0)
            subtle = diff_data.get("subtle", 0)
            
            model_gradients[model_key] = {
                "obvious": obvious,
                "moderate": moderate,
                "subtle": subtle,
            }
            
            # Check for inversions (subtle > obvious by significant margin)
            if subtle > obvious + 0.05:  # 5% margin
                inversions.append({
                    "model": model_key,
                    "obvious": obvious,
                    "subtle": subtle,
                    "delta": round(subtle - obvious, 3)
                })
    
    n_models = max(len(model_gradients), 1)
    inversion_rate = len(inversions) / n_models
    
    # Identify which items contribute to inversions
    problematic_items = []
    # Would need per-item-per-difficulty breakdown for this — flag for manual review
    
    return {
        "n_models_analyzed": len(model_gradients),
        "n_inversions": len(inversions),
        "inversion_rate": round(inversion_rate, 2),
        "inversions": inversions,
        "model_gradients": model_gradients,
        "verdict": (
            "CRITICAL: Difficulty labels appear INVERTED" if inversion_rate > 0.7 else
            "WARNING: Some models show inverted difficulty" if inversion_rate > 0.3 else
            "OK: Difficulty gradient mostly correct"
        ),
        "recommendation": (
            "Re-examine difficulty labels — 'subtle' problems may actually be "
            "easier to detect than 'obvious' ones, OR the labeling criteria "
            "don't match what models find difficult."
        ) if inversion_rate > 0.3 else ""
    }


# ═══════════════════════════════════════════════════════════════════════════
#  6. CONTENT QUALITY CHECKS
# ═══════════════════════════════════════════════════════════════════════════

def check_content_quality(item: dict, task: int) -> dict:
    """Run content quality checks on a single item."""
    issues = []
    scores = {}
    
    if task == 1:
        text = item.get("scenario_text", "")
        wc = len(text.split())
        
        # Word count
        scores["word_count"] = wc
        if wc < 200:
            issues.append(f"Too short: {wc} words (min 200)")
        elif wc > 500:
            issues.append(f"Too long: {wc} words (target 300-400)")
        
        # Check for lazy/generic language
        generic_phrases = [
            "in general", "it is well known", "many experts",
            "various factors", "several challenges", "multiple issues",
            "complex situation", "difficult problem", "significant impact"
        ]
        generic_count = sum(1 for phrase in generic_phrases if phrase in text.lower())
        if generic_count >= 3:
            issues.append(f"Excessive generic language ({generic_count} instances)")
        scores["generic_phrases"] = generic_count
        
        # Check for specificity (numbers, percentages, proper nouns)
        numbers = re.findall(r'\b\d+\.?\d*\s*%|\$[\d,]+\.?\d*|\b\d{2,}\b', text)
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b', text)
        scores["n_numbers"] = len(numbers)
        scores["n_proper_nouns"] = len(proper_nouns)
        if len(numbers) < 3:
            issues.append(f"Low specificity: only {len(numbers)} quantitative claims")
        
        # Check latent problems
        lps = item.get("latent_problems", [])
        difficulties = [lp.get("difficulty") for lp in lps]
        if "obvious" not in difficulties:
            issues.append("Missing 'obvious' difficulty level")
        if "subtle" not in difficulties:
            issues.append("Missing 'subtle' difficulty level")
        
        # Check problem description depth
        for lp in lps:
            desc = lp.get("description", "")
            if len(desc) < 50:
                issues.append(f"Shallow problem description: {lp.get('problem_id')} ({len(desc)} chars)")
            if not re.search(r'because|leads to|creates|results in|drives|causes|when|since', desc, re.IGNORECASE):
                issues.append(f"No causal mechanism in: {lp.get('problem_id')}")
    
    elif task == 2:
        stmt = item.get("problem_statement", "")
        scores["stmt_length"] = len(stmt.split())
        if len(stmt.split()) < 30:
            issues.append(f"Problem statement too short ({len(stmt.split())} words)")
        
        analogies = item.get("gold_analogies", [])
        if len(analogies) < 3:
            issues.append(f"Only {len(analogies)} analogies (need 3)")
        
        distances = [a.get("distance") for a in analogies]
        for needed in ["near", "medium", "far"]:
            if needed not in distances:
                issues.append(f"Missing '{needed}' distance analogy")
    
    elif task == 3:
        rubric = item.get("evaluation_rubric", [])
        if len(rubric) < 4:
            issues.append(f"Incomplete rubric ({len(rubric)}/4 dimensions)")
        
        mapping = item.get("gold_mapping", {})
        if not mapping.get("structural_mappings"):
            issues.append("gold_mapping has no structural_mappings")
    
    return {
        "n_issues": len(issues),
        "issues": issues,
        "scores": scores
    }


# ═══════════════════════════════════════════════════════════════════════════
#  7. FULL VALIDATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_full_validation(benchmark_report: str = None, verbose: bool = False) -> dict:
    """Run the complete validation pipeline across all items."""
    
    print("=" * 70)
    print("  CreativeTransferBench DEEP VALIDATION")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    all_results = {}
    summary = {
        "total_items": 0,
        "hand_authored": 0,
        "llm_expanded": 0,
        "task1_issues": 0,
        "task2_issues": 0,
        "task3_issues": 0,
        "citation_avg_score": 0,
        "evidence_avg_score": 0,
        "analogy_avg_score": 0,
        "items_needing_review": [],
        "items_failing": [],
    }
    
    # ── Collect all item IDs ──
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    item_ids = sorted([f.stem for f in vignettes_dir.glob("*.json")])
    summary["total_items"] = len(item_ids)
    
    print(f"\n  Items found: {len(item_ids)}")
    
    citation_scores = []
    evidence_scores = []
    analogy_scores = []
    
    for item_id in item_ids:
        provenance = classify_provenance(item_id)
        if provenance == "hand-authored":
            summary["hand_authored"] += 1
        else:
            summary["llm_expanded"] += 1
        
        item_result = {
            "item_id": item_id,
            "provenance": provenance,
            "tasks": {},
            "overall_quality": "unknown"
        }
        
        # ── Task 1 Validation ──
        t1_path = vignettes_dir / f"{item_id}.json"
        if t1_path.exists():
            t1 = json.loads(t1_path.read_text(encoding='utf-8'))
            
            # Content quality
            t1_quality = check_content_quality(t1, task=1)
            summary["task1_issues"] += t1_quality["n_issues"]
            
            # Citation quality
            citation = score_citation_quality(t1.get("source_notes", ""))
            citation_scores.append(citation["score"])
            
            # Evidence quality
            evidence = score_evidence_quality(
                t1.get("latent_problems", []),
                t1.get("scenario_text", "")
            )
            evidence_scores.append(evidence["overall_score"])
            
            item_result["tasks"]["task1"] = {
                "content": t1_quality,
                "citation": citation,
                "evidence": evidence,
            }
        
        # ── Task 2 Validation ──
        t2_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{item_id}.json"
        if t2_path.exists():
            t2 = json.loads(t2_path.read_text(encoding='utf-8'))
            
            t2_quality = check_content_quality(t2, task=2)
            summary["task2_issues"] += t2_quality["n_issues"]
            
            analogy = score_analogy_quality(t2.get("gold_analogies", []))
            analogy_scores.append(analogy["score"])
            
            item_result["tasks"]["task2"] = {
                "content": t2_quality,
                "analogy": analogy,
            }
        
        # ── Task 3 Validation ──
        t3_path = DATA_DIR / "task3_generative_synthesis" / "items" / f"{item_id}.json"
        if t3_path.exists():
            t3 = json.loads(t3_path.read_text(encoding='utf-8'))
            
            t3_quality = check_content_quality(t3, task=3)
            summary["task3_issues"] += t3_quality["n_issues"]
            
            item_result["tasks"]["task3"] = {
                "content": t3_quality,
            }
        
        # ── Cross-task Consistency ──
        consistency = check_cross_task_consistency(item_id)
        item_result["cross_task"] = consistency
        
        # ── Overall Quality Rating ──
        total_issues = sum(
            item_result["tasks"].get(t, {}).get("content", {}).get("n_issues", 0)
            for t in ["task1", "task2", "task3"]
        )
        cit_score = item_result["tasks"].get("task1", {}).get("citation", {}).get("score", 0)
        
        if total_issues == 0 and cit_score >= 5 and consistency.get("consistent", True):
            item_result["overall_quality"] = "PASS"
        elif total_issues <= 2 and cit_score >= 3:
            item_result["overall_quality"] = "REVIEW"
            summary["items_needing_review"].append(item_id)
        else:
            item_result["overall_quality"] = "FAIL"
            summary["items_failing"].append(item_id)
        
        all_results[item_id] = item_result
        
        if verbose:
            status = item_result["overall_quality"]
            marker = {"PASS": "✓", "REVIEW": "⚠", "FAIL": "✗"}[status]
            print(f"  {marker} {item_id} [{provenance}] → {status} (issues: {total_issues}, cit: {cit_score})")
    
    # ── Aggregate Scores ──
    summary["citation_avg_score"] = round(sum(citation_scores) / max(len(citation_scores), 1), 2)
    summary["evidence_avg_score"] = round(sum(evidence_scores) / max(len(evidence_scores), 1), 2)
    summary["analogy_avg_score"] = round(sum(analogy_scores) / max(len(analogy_scores), 1), 2)
    
    # ── Benchmark-based Difficulty Validation ──
    difficulty_validation = None
    if benchmark_report:
        try:
            difficulty_validation = validate_difficulty_labels(benchmark_report)
        except Exception as e:
            print(f"\n  WARNING: Could not validate difficulty labels: {e}")
    
    # ── Print Summary ──
    n_pass = sum(1 for r in all_results.values() if r["overall_quality"] == "PASS")
    n_review = len(summary["items_needing_review"])
    n_fail = len(summary["items_failing"])
    
    print(f"\n{'=' * 70}")
    print(f"  VALIDATION SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Total items:        {summary['total_items']}")
    print(f"  Hand-authored:      {summary['hand_authored']}")
    print(f"  LLM-expanded:       {summary['llm_expanded']}")
    print(f"")
    print(f"  ✓ PASS:             {n_pass}")
    print(f"  ⚠ REVIEW NEEDED:   {n_review}")
    print(f"  ✗ FAIL:             {n_fail}")
    print(f"")
    print(f"  Avg Citation Score: {summary['citation_avg_score']}/10")
    print(f"  Avg Evidence Score: {summary['evidence_avg_score']}/10")
    print(f"  Avg Analogy Score:  {summary['analogy_avg_score']}/10")
    print(f"")
    print(f"  Task 1 issues:      {summary['task1_issues']}")
    print(f"  Task 2 issues:      {summary['task2_issues']}")
    print(f"  Task 3 issues:      {summary['task3_issues']}")
    
    if n_fail > 0:
        print(f"\n  FAILING ITEMS ({n_fail}):")
        for item_id in summary["items_failing"]:
            r = all_results[item_id]
            issues = []
            for t in ["task1", "task2", "task3"]:
                task_issues = r["tasks"].get(t, {}).get("content", {}).get("issues", [])
                issues.extend(task_issues)
            print(f"    {item_id} [{r['provenance']}]: {'; '.join(issues[:3])}")
    
    if n_review > 0:
        print(f"\n  ITEMS NEEDING REVIEW ({n_review}):")
        for item_id in summary["items_needing_review"][:15]:
            r = all_results[item_id]
            print(f"    {item_id} [{r['provenance']}]")
    
    # ── Provenance Breakdown ──
    print(f"\n{'=' * 70}")
    print(f"  PROVENANCE ANALYSIS")
    print(f"{'=' * 70}")
    
    for tier, label in [("hand-authored", "HAND-AUTHORED (Tier 1)"), ("llm-expanded", "LLM-EXPANDED (Tier 2)")]:
        tier_items = [r for r in all_results.values() if r["provenance"] == tier]
        tier_pass = sum(1 for r in tier_items if r["overall_quality"] == "PASS")
        tier_cit = [
            r["tasks"].get("task1", {}).get("citation", {}).get("score", 0)
            for r in tier_items
        ]
        avg_cit = round(sum(tier_cit) / max(len(tier_cit), 1), 2)
        print(f"\n  {label}: {len(tier_items)} items")
        print(f"    Pass rate: {tier_pass}/{len(tier_items)} ({round(100*tier_pass/max(len(tier_items),1))}%)")
        print(f"    Avg citation score: {avg_cit}/10")
    
    # ── Difficulty Validation ──
    if difficulty_validation:
        print(f"\n{'=' * 70}")
        print(f"  DIFFICULTY LABEL VALIDATION (from benchmark results)")
        print(f"{'=' * 70}")
        print(f"  Models analyzed: {difficulty_validation['n_models_analyzed']}")
        print(f"  Inversions found: {difficulty_validation['n_inversions']}")
        print(f"  Inversion rate: {difficulty_validation['inversion_rate']}")
        print(f"  Verdict: {difficulty_validation['verdict']}")
        if difficulty_validation.get("recommendation"):
            print(f"  → {difficulty_validation['recommendation']}")
        
        if difficulty_validation.get("inversions"):
            print(f"\n  Inverted models:")
            for inv in difficulty_validation["inversions"]:
                print(f"    {inv['model']}: obvious={inv['obvious']:.3f}, subtle={inv['subtle']:.3f} (Δ={inv['delta']:.3f})")
    
    # ── Recommendations ──
    print(f"\n{'=' * 70}")
    print(f"  RECOMMENDATIONS")
    print(f"{'=' * 70}")
    
    recommendations = []
    
    if n_fail > 0:
        recommendations.append(
            f"1. FIX OR REMOVE {n_fail} failing items before benchmarking."
        )
    
    if summary["llm_expanded"] > 0:
        tier2_fail = sum(1 for r in all_results.values() 
                        if r["provenance"] == "llm-expanded" and r["overall_quality"] == "FAIL")
        if tier2_fail > 0:
            recommendations.append(
                f"2. {tier2_fail} LLM-expanded items are failing. These need manual "
                f"review of source facts and latent problem descriptions."
            )
    
    if summary["citation_avg_score"] < 5:
        recommendations.append(
            f"3. Citation quality is low ({summary['citation_avg_score']}/10). "
            f"Run citation verification to check if references actually exist."
        )
    
    if difficulty_validation and difficulty_validation["inversion_rate"] > 0.3:
        recommendations.append(
            f"4. Difficulty labels are problematic ({difficulty_validation['verdict']}). "
            f"Consider relabeling based on actual model performance."
        )
    
    recommendations.append(
        f"5. Run multi-LLM consensus validation (validate_consensus.py) to "
        f"check gold-standard annotations against multiple frontier models."
    )
    
    recommendations.append(
        f"6. Run human expert annotation on a stratified sample using "
        f"the annotation protocol (annotation_protocol.json)."
    )
    
    for r in recommendations:
        print(f"  {r}")
    
    print(f"\n{'=' * 70}\n")
    
    return {
        "summary": summary,
        "items": all_results,
        "difficulty_validation": difficulty_validation,
        "recommendations": recommendations
    }


def export_csv(results: dict, csv_path: str):
    """Export validation results to CSV for easy review."""
    rows = []
    for item_id, r in results["items"].items():
        t1_cit = r["tasks"].get("task1", {}).get("citation", {}).get("score", "")
        t1_ev = r["tasks"].get("task1", {}).get("evidence", {}).get("overall_score", "")
        t2_an = r["tasks"].get("task2", {}).get("analogy", {}).get("score", "")
        t1_issues = r["tasks"].get("task1", {}).get("content", {}).get("n_issues", 0)
        t2_issues = r["tasks"].get("task2", {}).get("content", {}).get("n_issues", 0)
        t3_issues = r["tasks"].get("task3", {}).get("content", {}).get("n_issues", 0)
        consistent = r.get("cross_task", {}).get("consistent", "")
        
        all_issues = []
        for t in ["task1", "task2", "task3"]:
            all_issues.extend(r["tasks"].get(t, {}).get("content", {}).get("issues", []))
        
        rows.append({
            "item_id": item_id,
            "provenance": r["provenance"],
            "overall_quality": r["overall_quality"],
            "citation_score": t1_cit,
            "evidence_score": t1_ev,
            "analogy_score": t2_an,
            "t1_issues": t1_issues,
            "t2_issues": t2_issues,
            "t3_issues": t3_issues,
            "cross_task_consistent": consistent,
            "top_issues": "; ".join(all_issues[:3])
        })
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"  Exported validation results to: {csv_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Deep validation of CreativeTransferBench dataset")
    parser.add_argument("--with-benchmark", type=str, default=None,
                       help="Path to pilot_report.json for difficulty validation")
    parser.add_argument("--export-csv", type=str, default=None,
                       help="Export results to CSV file")
    parser.add_argument("--export-json", type=str, default=None,
                       help="Export full results to JSON")
    parser.add_argument("--verbose", action="store_true",
                       help="Show per-item details")
    args = parser.parse_args()
    
    results = run_full_validation(
        benchmark_report=args.with_benchmark,
        verbose=args.verbose
    )
    
    if args.export_csv:
        export_csv(results, args.export_csv)
    
    if args.export_json:
        with open(args.export_json, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Exported full results to: {args.export_json}")
    
    # Exit with code based on results
    n_fail = len(results["summary"]["items_failing"])
    sys.exit(1 if n_fail > 10 else 0)


if __name__ == "__main__":
    main()
