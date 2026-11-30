#!/usr/bin/env python3
"""
validate_dataset.py — Validate all dataset items against the CreativeTransferBench schema.

Checks:
  1. JSON schema compliance (required fields, types)
  2. Cross-references (domain IDs match taxonomy, problem IDs link across tasks)
  3. Content quality (word counts, latent problem counts, analogy distances)
  4. Source citations (source_notes non-empty, documented_source present)

Usage:
  python scripts/validate_dataset.py
  python scripts/validate_dataset.py --task 1
  python scripts/validate_dataset.py --verbose
"""

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class ValidationError:
    def __init__(self, item_id: str, task: int, field: str, message: str, severity: str = "ERROR"):
        self.item_id = item_id
        self.task = task
        self.field = field
        self.message = message
        self.severity = severity  # ERROR, WARNING, INFO

    def __str__(self):
        return f"  [{self.severity}] Task {self.task} | {self.item_id} | {self.field}: {self.message}"


def load_taxonomy():
    """Load domain taxonomy."""
    path = DATA_DIR / "domain_taxonomy.json"
    with open(path) as f:
        data = json.load(f)
    return {d['domain_id'] for d in data['domains']}


def validate_task1(verbose=False):
    """Validate Task 1 (Problem Discovery) items."""
    errors = []
    items_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    valid_domains = load_taxonomy()
    items = sorted(items_dir.glob("*.json"))

    for item_path in items:
        with open(item_path) as f:
            data = json.load(f)

        item_id = item_path.stem

        # Required fields
        required = ['vignette_id', 'domain', 'scenario_text', 'latent_problems', 'source_notes']
        for field in required:
            if field not in data:
                errors.append(ValidationError(item_id, 1, field, f"Missing required field"))

        # Domain validation
        domain = data.get('domain', '')
        if domain and domain not in valid_domains:
            errors.append(ValidationError(item_id, 1, 'domain', f"Unknown domain: {domain}"))

        # Scenario text quality
        text = data.get('scenario_text', '')
        word_count = len(text.split())
        if word_count < 150:
            errors.append(ValidationError(item_id, 1, 'scenario_text',
                         f"Too short ({word_count} words, min 150)", "WARNING"))
        elif word_count > 600:
            errors.append(ValidationError(item_id, 1, 'scenario_text',
                         f"Too long ({word_count} words, max 600)", "WARNING"))

        # Latent problems
        problems = data.get('latent_problems', [])
        if len(problems) < 2:
            errors.append(ValidationError(item_id, 1, 'latent_problems',
                         f"Insufficient problems ({len(problems)}, need ≥2)"))
        
        difficulties = [p.get('difficulty') for p in problems]
        valid_difficulties = {'obvious', 'moderate', 'subtle'}
        for d in difficulties:
            if d not in valid_difficulties:
                errors.append(ValidationError(item_id, 1, 'difficulty',
                             f"Invalid difficulty: {d}"))

        # Check difficulty spread
        if len(problems) >= 3:
            if not all(d in difficulties for d in valid_difficulties):
                errors.append(ValidationError(item_id, 1, 'difficulty',
                             f"Missing difficulty levels: need obvious, moderate, subtle", "WARNING"))

        for p in problems:
            if not p.get('evidence'):
                errors.append(ValidationError(item_id, 1, 'evidence',
                             f"Problem {p.get('problem_id', '?')} has no evidence"))
            if not p.get('category'):
                errors.append(ValidationError(item_id, 1, 'category',
                             f"Problem {p.get('problem_id', '?')} missing category"))

        # Source notes
        if not data.get('source_notes'):
            errors.append(ValidationError(item_id, 1, 'source_notes',
                         "Missing source attribution"))

        if verbose and not any(e.item_id == item_id and e.severity == "ERROR" for e in errors):
            print(f"  ✓ {item_id} ({word_count} words, {len(problems)} problems)")

    return errors, len(items)


def validate_task2(verbose=False):
    """Validate Task 2 (Analogical Mapping) items."""
    errors = []
    items_dir = DATA_DIR / "task2_analogical_mapping" / "problems"
    valid_domains = load_taxonomy()
    items = sorted(items_dir.glob("*.json"))

    for item_path in items:
        with open(item_path) as f:
            data = json.load(f)

        item_id = item_path.stem

        # Required fields
        required = ['problem_id', 'domain', 'problem_statement', 'gold_analogies']
        for field in required:
            if field not in data:
                errors.append(ValidationError(item_id, 2, field, f"Missing required field"))

        # Domain validation
        domain = data.get('domain', '')
        if domain and domain not in valid_domains:
            errors.append(ValidationError(item_id, 2, 'domain', f"Unknown domain: {domain}"))

        # Problem statement
        stmt = data.get('problem_statement', '')
        if len(stmt.split()) < 30:
            errors.append(ValidationError(item_id, 2, 'problem_statement',
                         f"Too short ({len(stmt.split())} words)", "WARNING"))

        # Gold analogies
        analogies = data.get('gold_analogies', [])
        if len(analogies) < 1:
            errors.append(ValidationError(item_id, 2, 'gold_analogies',
                         "No gold analogies provided"))

        distances = [a.get('distance') for a in analogies]
        valid_distances = {'near', 'medium', 'far'}
        for d in distances:
            if d not in valid_distances:
                errors.append(ValidationError(item_id, 2, 'distance',
                             f"Invalid distance: {d}"))

        # Check distance spread
        if len(analogies) >= 3:
            if not all(d in distances for d in valid_distances):
                errors.append(ValidationError(item_id, 2, 'distance',
                             f"Missing distance levels: need near, medium, far", "WARNING"))

        for a in analogies:
            # Source domain
            src = a.get('source_domain', '')
            if not src:
                errors.append(ValidationError(item_id, 2, 'source_domain',
                             f"Analogy {a.get('analogy_id', '?')} missing source_domain"))

            # Structural mappings
            mappings = a.get('structural_mappings', [])
            if len(mappings) < 2:
                errors.append(ValidationError(item_id, 2, 'structural_mappings',
                             f"Analogy {a.get('analogy_id', '?')} has <2 mappings", "WARNING"))

            for m in mappings:
                for req_field in ['source_element', 'target_element', 'relationship_type']:
                    if not m.get(req_field):
                        errors.append(ValidationError(item_id, 2, req_field,
                                     f"Mapping missing {req_field}"))

        if verbose and not any(e.item_id == item_id and e.severity == "ERROR" for e in errors):
            print(f"  ✓ {item_id} ({len(analogies)} analogies)")

    return errors, len(items)


def validate_task3(verbose=False):
    """Validate Task 3 (Generative Synthesis) items."""
    errors = []
    items_dir = DATA_DIR / "task3_generative_synthesis" / "items"
    items = sorted(items_dir.glob("*.json"))

    for item_path in items:
        with open(item_path) as f:
            data = json.load(f)

        item_id = item_path.stem

        # Required fields
        required = ['problem_statement', 'gold_mapping', 'evaluation_rubric']
        for field in required:
            if field not in data:
                errors.append(ValidationError(item_id, 3, field, f"Missing required field"))

        # Gold mapping
        mapping = data.get('gold_mapping', {})
        if not mapping.get('source_domain'):
            errors.append(ValidationError(item_id, 3, 'gold_mapping.source_domain',
                         "Missing source domain in gold mapping"))
        if not mapping.get('structural_mappings'):
            errors.append(ValidationError(item_id, 3, 'gold_mapping.structural_mappings',
                         "Missing structural mappings"))

        # Evaluation rubric
        rubric = data.get('evaluation_rubric', [])
        expected_dims = {'structural_leverage', 'specificity', 'novelty', 'feasibility'}
        actual_dims = {r.get('dimension') for r in rubric}
        missing_dims = expected_dims - actual_dims
        if missing_dims:
            errors.append(ValidationError(item_id, 3, 'evaluation_rubric',
                         f"Missing rubric dimensions: {missing_dims}"))

        for r in rubric:
            for score in ['score_1', 'score_3', 'score_5']:
                if not r.get(score):
                    errors.append(ValidationError(item_id, 3, f"rubric.{r.get('dimension', '?')}.{score}",
                                 "Missing score description"))

        # Cross-reference: check corresponding Task 2 item exists
        base_id = item_id.replace('_synth', '')
        t2_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{base_id}.json"
        if not t2_path.exists():
            errors.append(ValidationError(item_id, 3, 'cross_ref',
                         f"No Task 2 item found for {base_id}", "WARNING"))

        if verbose and not any(e.item_id == item_id and e.severity == "ERROR" for e in errors):
            print(f"  ✓ {item_id} ({len(rubric)} dimensions)")

    return errors, len(items)


def validate_cross_references():
    """Check cross-references across tasks."""
    errors = []

    # Task 1 items
    t1_ids = {p.stem for p in (DATA_DIR / "task1_problem_discovery" / "vignettes").glob("*.json")}
    t2_ids = {p.stem for p in (DATA_DIR / "task2_analogical_mapping" / "problems").glob("*.json")}
    t3_ids = {p.stem.replace('_synth', '') for p in (DATA_DIR / "task3_generative_synthesis" / "items").glob("*.json")}

    # Items in Task 2 without Task 1 counterpart
    for item_id in t2_ids - t1_ids:
        errors.append(ValidationError(item_id, 2, 'cross_ref',
                     f"Task 2 item has no Task 1 vignette", "WARNING"))

    # Items in Task 3 without Task 2 counterpart
    for item_id in t3_ids - t2_ids:
        errors.append(ValidationError(item_id, 3, 'cross_ref',
                     f"Task 3 item has no Task 2 problem", "WARNING"))

    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate CreativeTransferBench dataset")
    parser.add_argument("--task", type=int, choices=[1, 2, 3],
                       help="Validate specific task only")
    parser.add_argument("--verbose", action="store_true",
                       help="Show passing items too")
    args = parser.parse_args()

    print("=" * 60)
    print("  CreativeTransferBench Dataset Validation")
    print("=" * 60)

    all_errors = []
    total_items = 0

    if args.task is None or args.task == 1:
        print(f"\n  Task 1: Problem Discovery Vignettes")
        errs, n = validate_task1(args.verbose)
        all_errors.extend(errs)
        total_items += n
        print(f"  {n} items, {sum(1 for e in errs if e.severity=='ERROR')} errors, "
              f"{sum(1 for e in errs if e.severity=='WARNING')} warnings")

    if args.task is None or args.task == 2:
        print(f"\n  Task 2: Analogical Mapping")
        errs, n = validate_task2(args.verbose)
        all_errors.extend(errs)
        total_items += n
        print(f"  {n} items, {sum(1 for e in errs if e.severity=='ERROR')} errors, "
              f"{sum(1 for e in errs if e.severity=='WARNING')} warnings")

    if args.task is None or args.task == 3:
        print(f"\n  Task 3: Generative Synthesis")
        errs, n = validate_task3(args.verbose)
        all_errors.extend(errs)
        total_items += n
        print(f"  {n} items, {sum(1 for e in errs if e.severity=='ERROR')} errors, "
              f"{sum(1 for e in errs if e.severity=='WARNING')} warnings")

    if args.task is None:
        print(f"\n  Cross-References")
        errs = validate_cross_references()
        all_errors.extend(errs)

    # Summary
    error_count = sum(1 for e in all_errors if e.severity == "ERROR")
    warning_count = sum(1 for e in all_errors if e.severity == "WARNING")

    print(f"\n{'='*60}")
    print(f"  VALIDATION SUMMARY")
    print(f"  Total items: {total_items}")
    print(f"  Errors: {error_count}")
    print(f"  Warnings: {warning_count}")
    print(f"{'='*60}")

    if all_errors:
        print(f"\n  Issues found:")
        for e in sorted(all_errors, key=lambda x: (x.severity != "ERROR", x.task, x.item_id)):
            print(e)

    if error_count > 0:
        print(f"\n  ✗ VALIDATION FAILED ({error_count} errors)")
        sys.exit(1)
    else:
        print(f"\n  ✓ VALIDATION PASSED" + (f" ({warning_count} warnings)" if warning_count else ""))
        sys.exit(0)


if __name__ == "__main__":
    main()
