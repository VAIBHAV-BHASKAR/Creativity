#!/usr/bin/env python3
"""
validate_consensus.py — Multi-LLM Consensus Validation for CreativeTransferBench

Uses multiple frontier LLMs to independently validate the gold-standard
annotations in the dataset. This addresses the core question: are the
ground-truth labels actually correct?

For each item, asks 2-3 different LLMs to:
  Task 1: Identify latent problems from the vignette (without seeing gold labels)
          → Compare their answers to the gold labels
  Task 2: Rate whether each gold analogy is structurally valid
  Task 3: Check if rubric dimensions are appropriate

Reports inter-model agreement and flags items where models disagree with
the gold standard, indicating questionable annotations.

Usage:
  python scripts/validate_consensus.py --provider groq --models llama-3.3-70b-versatile qwen/qwen3-32b
  python scripts/validate_consensus.py --provider google --models gemini-2.5-flash --task 1
  python scripts/validate_consensus.py --export-csv consensus_results.csv
"""

import argparse
import json
import os
import re
import sys
import time
import csv
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ═══════════════════════════════════════════════════════════════════════════
#  LLM CLIENTS
# ═══════════════════════════════════════════════════════════════════════════

def get_client(provider: str):
    """Initialize API client for a provider."""
    if provider == "groq":
        from openai import OpenAI
        return OpenAI(
            api_key=os.environ.get("GROQ_API_KEY", ""),
            base_url="https://api.groq.com/openai/v1"
        )
    elif provider == "google":
        from google import genai
        return genai.Client(api_key=os.environ.get("GOOGLE_API_KEY", ""))
    elif provider == "openai":
        from openai import OpenAI
        return OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
    elif provider == "anthropic":
        from anthropic import Anthropic
        return Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    else:
        raise ValueError(f"Unknown provider: {provider}")


def query_llm(client, provider: str, model: str, prompt: str, 
              max_retries: int = 3, delay: float = 5.0) -> str:
    """Query an LLM and return the response text."""
    for attempt in range(max_retries):
        try:
            if provider == "google":
                response = client.models.generate_content(
                    model=model, contents=prompt,
                    config={"temperature": 0.1, "max_output_tokens": 4096}
                )
                return response.text or ""
            elif provider == "anthropic":
                response = client.messages.create(
                    model=model,
                    max_tokens=4096,
                    temperature=0.1,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text or ""
            else:  # openai-compatible (groq, openai)
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=4096,
                )
                text = response.choices[0].message.content or ""
                # Strip <think> tags from reasoning models
                text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
                return text
        except Exception as e:
            if attempt < max_retries - 1:
                wait = delay * (attempt + 1)
                print(f"    Retry {attempt+1}: {str(e)[:60]}... waiting {wait}s")
                time.sleep(wait)
            else:
                print(f"    FAILED after {max_retries} attempts: {str(e)[:80]}")
                return ""


# ═══════════════════════════════════════════════════════════════════════════
#  TASK 1: BLIND PROBLEM DISCOVERY VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

TASK1_VALIDATION_PROMPT = """You are validating a benchmark dataset for measuring AI creativity.

Read this scenario and identify ALL latent operational problems, inefficiencies, 
or structural weaknesses that are embedded in the description. A latent problem 
is NOT explicitly stated as a problem — it must be INFERRED from the facts.

SCENARIO:
{scenario_text}

For each problem you find, provide:
1. A 1-2 sentence description 
2. The specific evidence from the text that supports it
3. A difficulty rating: "obvious" (easy to spot), "moderate" (requires some inference), or "subtle" (requires deep structural reasoning)
4. A category: resource_mismatch, feedback_loop, coordination_failure, information_asymmetry, incentive_misalignment, or temporal_mismatch

Output as a JSON array. Output ONLY valid JSON, no commentary:
[
  {{
    "description": "...",
    "evidence": ["quote1", "quote2"],
    "difficulty": "obvious|moderate|subtle",
    "category": "..."
  }}
]"""


def validate_task1_item(client, provider: str, model: str, item: dict, call_delay: float) -> dict:
    """Have an LLM independently discover problems, compare to gold standard."""
    
    prompt = TASK1_VALIDATION_PROMPT.format(scenario_text=item["scenario_text"])
    raw = query_llm(client, provider, model, prompt)
    time.sleep(call_delay)
    
    # Parse response
    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = "\n".join(clean.split("\n")[1:])
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        clean = re.sub(r',\s*}', '}', clean)
        clean = re.sub(r',\s*]', ']', clean)
        discovered = json.loads(clean.strip())
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            try:
                discovered = json.loads(match.group())
            except json.JSONDecodeError:
                return {"error": "Failed to parse LLM response", "raw": raw[:200]}
        else:
            return {"error": "No JSON array in response", "raw": raw[:200]}
    
    # Compare to gold standard
    gold_problems = item.get("latent_problems", [])
    gold_descriptions = [lp.get("description", "") for lp in gold_problems]
    discovered_descriptions = [d.get("description", "") for d in discovered]
    
    # Simple text overlap matching (semantic matching would need sentence-transformers)
    matches = 0
    gold_matched = set()
    for disc in discovered_descriptions:
        disc_words = set(disc.lower().split())
        best_overlap = 0
        best_idx = -1
        for j, gold in enumerate(gold_descriptions):
            if j in gold_matched:
                continue
            gold_words = set(gold.lower().split())
            overlap = len(disc_words & gold_words) / max(len(disc_words | gold_words), 1)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = j
        if best_overlap > 0.15 and best_idx >= 0:  # Low threshold since different wording
            matches += 1
            gold_matched.add(best_idx)
    
    # Check difficulty agreement
    disc_difficulties = [d.get("difficulty", "unknown") for d in discovered]
    gold_difficulties = [lp.get("difficulty", "unknown") for lp in gold_problems]
    
    return {
        "n_discovered": len(discovered),
        "n_gold": len(gold_problems),
        "n_matched": matches,
        "recall": round(matches / max(len(gold_problems), 1), 2),
        "precision": round(matches / max(len(discovered), 1), 2),
        "gold_difficulties": gold_difficulties,
        "discovered_difficulties": disc_difficulties,
        "extra_problems": max(len(discovered) - len(gold_problems), 0),
        "missed_problems": max(len(gold_problems) - matches, 0),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  TASK 2: ANALOGY VALIDITY CHECK
# ═══════════════════════════════════════════════════════════════════════════

TASK2_VALIDATION_PROMPT = """You are a domain expert validating the quality of a cross-domain analogy.

PROBLEM (in {target_domain}):
{problem_statement}

PROPOSED ANALOGY (from {source_domain}, distance: {distance}):
{analogy_description}

STRUCTURAL MAPPINGS:
{mappings_text}

Rate this analogy on a 1-5 scale for each dimension:
1. structural_validity: Are the structural mappings actually parallel? (1=superficial, 5=deep structural)
2. distance_accuracy: Is the labeled distance ({distance}) correct? (1=wrong label, 5=perfect label)
3. explanatory_power: Does the analogy actually illuminate the problem? (1=no insight, 5=genuinely illuminating)
4. specificity: Are the mappings concrete or hand-wavy? (1=vague, 5=precise)

Output as a JSON object:
{{
  "structural_validity": <1-5>,
  "distance_accuracy": <1-5>,
  "explanatory_power": <1-5>,
  "specificity": <1-5>,
  "overall_valid": <true or false>,
  "issues": ["<any problems you see>"]
}}

Output ONLY valid JSON."""


def validate_task2_analogy(client, provider: str, model: str, 
                           problem: dict, analogy: dict, call_delay: float) -> dict:
    """Have an LLM validate a single analogy."""
    
    mappings_text = ""
    for m in analogy.get("structural_mappings", []):
        mappings_text += f"  {m.get('source_element', '?')} → {m.get('target_element', '?')}"
        mappings_text += f" ({m.get('relationship_type', '?')})\n"
        if m.get("explanation"):
            mappings_text += f"    Explanation: {m['explanation']}\n"
    
    prompt = TASK2_VALIDATION_PROMPT.format(
        target_domain=problem.get("domain", "unknown"),
        problem_statement=problem.get("problem_statement", ""),
        source_domain=analogy.get("source_domain", "unknown"),
        distance=analogy.get("distance", "unknown"),
        analogy_description=analogy.get("source_description", ""),
        mappings_text=mappings_text or "(no mappings provided)"
    )
    
    raw = query_llm(client, provider, model, prompt)
    time.sleep(call_delay)
    
    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = "\n".join(clean.split("\n")[1:])
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        result = json.loads(clean.strip())
        return result
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"error": "Failed to parse", "raw": raw[:200]}


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_consensus_validation(provider: str, models: list[str], tasks: list[int],
                             item_filter: str = None, call_delay: float = 4.0,
                             max_items: int = None, verbose: bool = False) -> dict:
    """Run multi-model consensus validation."""
    
    print(f"\n{'=' * 70}")
    print(f"  MULTI-LLM CONSENSUS VALIDATION")
    print(f"  Provider: {provider}")
    print(f"  Models: {', '.join(models)}")
    print(f"  Tasks: {tasks}")
    print(f"{'=' * 70}\n")
    
    client = get_client(provider)
    
    # Load items
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    problems_dir = DATA_DIR / "task2_analogical_mapping" / "problems"
    
    item_ids = sorted([f.stem for f in vignettes_dir.glob("*.json")])
    if item_filter:
        item_ids = [i for i in item_ids if item_filter in i]
    if max_items:
        item_ids = item_ids[:max_items]
    
    all_results = {}
    
    for idx, item_id in enumerate(item_ids):
        print(f"  [{idx+1}/{len(item_ids)}] {item_id}")
        item_results = {"item_id": item_id, "models": {}}
        
        # ── Task 1 Validation ──
        if 1 in tasks:
            t1_path = vignettes_dir / f"{item_id}.json"
            if t1_path.exists():
                t1 = json.loads(t1_path.read_text(encoding='utf-8'))
                
                for model in models:
                    print(f"    Task 1 → {model}...", end=" ", flush=True)
                    result = validate_task1_item(client, provider, model, t1, call_delay)
                    
                    if model not in item_results["models"]:
                        item_results["models"][model] = {}
                    item_results["models"][model]["task1"] = result
                    
                    if "error" in result:
                        print(f"ERROR: {result['error'][:40]}")
                    else:
                        print(f"found {result['n_discovered']}/{result['n_gold']}, "
                              f"recall={result['recall']}")
        
        # ── Task 2 Validation (sample first analogy per item) ──
        if 2 in tasks:
            t2_path = problems_dir / f"{item_id}.json"
            if t2_path.exists():
                t2 = json.loads(t2_path.read_text(encoding='utf-8'))
                analogies = t2.get("gold_analogies", [])
                
                for analogy in analogies[:1]:  # Just validate first analogy per item
                    for model in models:
                        print(f"    Task 2 ({analogy.get('distance', '?')}) → {model}...", 
                              end=" ", flush=True)
                        result = validate_task2_analogy(
                            client, provider, model, t2, analogy, call_delay
                        )
                        
                        if model not in item_results["models"]:
                            item_results["models"][model] = {}
                        if "task2" not in item_results["models"][model]:
                            item_results["models"][model]["task2"] = []
                        item_results["models"][model]["task2"].append(result)
                        
                        if "error" in result:
                            print(f"ERROR")
                        else:
                            valid = result.get("overall_valid", "?")
                            sv = result.get("structural_validity", "?")
                            print(f"valid={valid}, struct={sv}/5")
        
        all_results[item_id] = item_results
    
    # ── Aggregate & Analyze ──
    print(f"\n{'=' * 70}")
    print(f"  CONSENSUS ANALYSIS")
    print(f"{'=' * 70}")
    
    if 1 in tasks:
        print(f"\n  Task 1 — Problem Discovery Agreement:")
        for model in models:
            recalls = [
                all_results[iid]["models"].get(model, {}).get("task1", {}).get("recall", None)
                for iid in all_results
            ]
            recalls = [r for r in recalls if r is not None]
            avg_recall = sum(recalls) / max(len(recalls), 1)
            
            extras = [
                all_results[iid]["models"].get(model, {}).get("task1", {}).get("extra_problems", 0)
                for iid in all_results
            ]
            avg_extra = sum(extras) / max(len(extras), 1)
            
            print(f"    {model}:")
            print(f"      Avg gold-standard recall: {avg_recall:.2f}")
            print(f"      Avg extra problems found:  {avg_extra:.1f}")
            
            if avg_recall < 0.4:
                print(f"      ⚠ LOW RECALL — gold labels may be too specific or non-obvious")
            if avg_extra > 2:
                print(f"      ⚠ MANY EXTRAS — gold labels may be missing valid problems")
    
    if 2 in tasks:
        print(f"\n  Task 2 — Analogy Validity:")
        for model in models:
            validities = []
            struct_scores = []
            for iid in all_results:
                t2_results = all_results[iid]["models"].get(model, {}).get("task2", [])
                for r in t2_results:
                    if "error" not in r:
                        validities.append(r.get("overall_valid", None))
                        struct_scores.append(r.get("structural_validity", 0))
            
            valid_rate = sum(1 for v in validities if v) / max(len(validities), 1)
            avg_struct = sum(struct_scores) / max(len(struct_scores), 1)
            
            print(f"    {model}:")
            print(f"      Analogy valid rate: {valid_rate:.2f}")
            print(f"      Avg structural score: {avg_struct:.1f}/5")
            
            if valid_rate < 0.6:
                print(f"      ⚠ MANY INVALID ANALOGIES — gold analogies need review")
    
    # Flag disagreement items
    disagreement_items = []
    for iid, data in all_results.items():
        model_verdicts = []
        for model in models:
            t1 = data["models"].get(model, {}).get("task1", {})
            if t1 and "recall" in t1:
                model_verdicts.append(t1["recall"])
        
        if model_verdicts and max(model_verdicts) - min(model_verdicts) > 0.5:
            disagreement_items.append(iid)
    
    if disagreement_items:
        print(f"\n  Items with high inter-model disagreement ({len(disagreement_items)}):")
        for iid in disagreement_items[:10]:
            scores = []
            for model in models:
                r = all_results[iid]["models"].get(model, {}).get("task1", {}).get("recall", "?")
                scores.append(f"{model.split('/')[-1]}={r}")
            print(f"    {iid}: {', '.join(scores)}")
    
    return {
        "results": all_results,
        "disagreement_items": disagreement_items,
        "models_used": models,
        "provider": provider,
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-LLM consensus validation")
    parser.add_argument("--provider", required=True, 
                       choices=["groq", "google", "openai", "anthropic"])
    parser.add_argument("--models", nargs="+", required=True,
                       help="Model IDs to use for validation")
    parser.add_argument("--task", type=int, nargs="+", default=[1, 2],
                       help="Which tasks to validate (default: 1 2)")
    parser.add_argument("--item", type=str, default=None,
                       help="Filter to items containing this string")
    parser.add_argument("--max-items", type=int, default=None,
                       help="Maximum items to process")
    parser.add_argument("--call-delay", type=float, default=4.0,
                       help="Delay between API calls in seconds")
    parser.add_argument("--export-csv", type=str, default=None)
    parser.add_argument("--export-json", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    
    results = run_consensus_validation(
        provider=args.provider,
        models=args.models,
        tasks=args.task,
        item_filter=args.item,
        call_delay=args.call_delay,
        max_items=args.max_items,
        verbose=args.verbose,
    )
    
    if args.export_json:
        with open(args.export_json, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Exported to: {args.export_json}")
    
    if args.export_csv:
        rows = []
        for iid, data in results["results"].items():
            row = {"item_id": iid}
            for model in args.models:
                short = model.split("/")[-1][:20]
                t1 = data["models"].get(model, {}).get("task1", {})
                row[f"{short}_recall"] = t1.get("recall", "")
                row[f"{short}_found"] = t1.get("n_discovered", "")
                row[f"{short}_extra"] = t1.get("extra_problems", "")
            rows.append(row)
        
        if rows:
            with open(args.export_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"  Exported CSV to: {args.export_csv}")
    
    print()


if __name__ == "__main__":
    main()
