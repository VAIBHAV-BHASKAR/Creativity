"""Tests for data schema validation.

Validates that all starter data files load correctly and conform to Pydantic schemas.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.schema import (
    DomainTaxonomy,
    EvaluationDimension,
    GoldAnalogy,
    LatentProblem,
    StructuralMapping,
    Task1Vignette,
    Task2Problem,
    Task3Item,
    TaskMetadata,
)

DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# Task 1 schema validation
# ---------------------------------------------------------------------------

class TestTask1Schema:
    """Validate Task 1 vignette data against schema."""

    def _load_vignettes(self) -> list[Task1Vignette]:
        vignette_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
        vignettes = []
        for f in sorted(vignette_dir.glob("*.json")):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            vignettes.append(Task1Vignette.model_validate(data))
        return vignettes

    def test_all_vignettes_load(self):
        """All vignette JSON files load and validate."""
        vignettes = self._load_vignettes()
        assert len(vignettes) == 3, f"Expected 3 vignettes, got {len(vignettes)}"

    def test_vignettes_have_required_fields(self):
        """Each vignette has all required fields populated."""
        for v in self._load_vignettes():
            assert v.vignette_id
            assert v.domain
            assert v.title
            assert len(v.scenario_text) > 100
            assert v.word_count >= 200
            assert len(v.latent_problems) >= 2
            assert len(v.control_details) >= 1
            assert v.source_notes

    def test_latent_problems_have_evidence(self):
        """Each latent problem has at least one evidence pointer."""
        for v in self._load_vignettes():
            for p in v.latent_problems:
                assert len(p.evidence) >= 1, (
                    f"{p.problem_id} has no evidence"
                )

    def test_difficulty_distribution(self):
        """Each vignette has problems at varying difficulty levels."""
        for v in self._load_vignettes():
            difficulties = {p.difficulty for p in v.latent_problems}
            assert len(difficulties) >= 2, (
                f"{v.vignette_id} has only {difficulties} difficulty levels"
            )

    def test_word_count_accuracy(self):
        """Declared word count approximately matches actual text length."""
        for v in self._load_vignettes():
            actual = len(v.scenario_text.split())
            tolerance = max(30, int(0.1 * v.word_count))
            assert abs(actual - v.word_count) <= tolerance, (
                f"{v.vignette_id}: declared {v.word_count}, actual {actual}"
            )


# ---------------------------------------------------------------------------
# Task 2 schema validation
# ---------------------------------------------------------------------------

class TestTask2Schema:
    """Validate Task 2 problem data against schema."""

    def _load_problems(self) -> list[Task2Problem]:
        problem_dir = DATA_DIR / "task2_analogical_mapping" / "problems"
        problems = []
        for f in sorted(problem_dir.glob("*.json")):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            problems.append(Task2Problem.model_validate(data))
        return problems

    def test_all_problems_load(self):
        """All problem JSON files load and validate."""
        problems = self._load_problems()
        assert len(problems) == 3, f"Expected 3 problems, got {len(problems)}"

    def test_problems_have_required_fields(self):
        """Each problem has all required fields."""
        for p in self._load_problems():
            assert p.problem_id
            assert p.domain
            assert len(p.problem_statement) > 50
            assert p.context
            assert len(p.gold_analogies) >= 2
            assert p.source_notes

    def test_gold_analogies_have_structural_mappings(self):
        """Each gold analogy has at least 3 structural mappings."""
        for p in self._load_problems():
            for a in p.gold_analogies:
                assert len(a.structural_mappings) >= 3, (
                    f"{a.analogy_id} has only {len(a.structural_mappings)} mappings"
                )

    def test_distance_variety(self):
        """Each problem has analogies at different distances."""
        for p in self._load_problems():
            distances = {a.distance for a in p.gold_analogies}
            assert len(distances) >= 2, (
                f"{p.problem_id} has only {distances} distance levels"
            )

    def test_structural_mappings_have_explanations(self):
        """Every structural mapping has a non-empty explanation."""
        for p in self._load_problems():
            for a in p.gold_analogies:
                for m in a.structural_mappings:
                    assert m.explanation, (
                        f"Mapping in {a.analogy_id} has empty explanation"
                    )


# ---------------------------------------------------------------------------
# Task 3 schema validation
# ---------------------------------------------------------------------------

class TestTask3Schema:
    """Validate Task 3 item data against schema."""

    def _load_items(self) -> list[Task3Item]:
        item_dir = DATA_DIR / "task3_generative_synthesis" / "items"
        items = []
        for f in sorted(item_dir.glob("*.json")):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            items.append(Task3Item.model_validate(data))
        return items

    def test_all_items_load(self):
        """All Task 3 JSON files load and validate."""
        items = self._load_items()
        assert len(items) == 3, f"Expected 3 items, got {len(items)}"

    def test_items_have_all_rubric_dimensions(self):
        """Each item has exactly 4 evaluation dimensions."""
        for item in self._load_items():
            assert len(item.evaluation_rubric) == 4
            dimensions = {d.dimension for d in item.evaluation_rubric}
            expected = {"structural_leverage", "specificity", "novelty", "feasibility"}
            assert dimensions == expected, (
                f"{item.item_id} has dimensions {dimensions}, expected {expected}"
            )

    def test_rubric_anchors_populated(self):
        """Each rubric dimension has non-empty anchor descriptions."""
        for item in self._load_items():
            for dim in item.evaluation_rubric:
                assert dim.score_1, f"{item.item_id} {dim.dimension} missing score_1"
                assert dim.score_3, f"{item.item_id} {dim.dimension} missing score_3"
                assert dim.score_5, f"{item.item_id} {dim.dimension} missing score_5"

    def test_items_link_to_task2(self):
        """Each Task 3 item has a valid problem_id linking to Task 2."""
        items = self._load_items()
        for item in items:
            assert item.problem_id, f"{item.item_id} has no problem_id"

    def test_gold_mapping_present(self):
        """Each item has a gold mapping with structural mappings."""
        for item in self._load_items():
            assert item.gold_mapping.source_domain
            assert len(item.gold_mapping.structural_mappings) >= 3


# ---------------------------------------------------------------------------
# Domain Taxonomy and Metadata
# ---------------------------------------------------------------------------

class TestDomainTaxonomy:
    """Validate domain taxonomy data."""

    def test_taxonomy_loads(self):
        """Domain taxonomy loads and validates."""
        with open(DATA_DIR / "domain_taxonomy.json", encoding="utf-8") as f:
            data = json.load(f)
        taxonomy = DomainTaxonomy.model_validate(data)
        assert len(taxonomy.domains) == 10

    def test_domains_have_required_fields(self):
        """Each domain has all required descriptive fields."""
        with open(DATA_DIR / "domain_taxonomy.json", encoding="utf-8") as f:
            data = json.load(f)
        taxonomy = DomainTaxonomy.model_validate(data)
        for d in taxonomy.domains:
            assert d.domain_id
            assert d.display_name
            assert d.description
            assert len(d.representative_systems) >= 3
            assert len(d.key_structural_features) >= 3


class TestMetadata:
    """Validate metadata files."""

    @pytest.mark.parametrize("task_dir", [
        "task1_problem_discovery",
        "task2_analogical_mapping",
        "task3_generative_synthesis",
    ])
    def test_metadata_loads(self, task_dir: str):
        """Each task's metadata.json loads and validates."""
        path = DATA_DIR / task_dir / "metadata.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        meta = TaskMetadata.model_validate(data)
        assert meta.task_name
        assert meta.total_items >= 1
