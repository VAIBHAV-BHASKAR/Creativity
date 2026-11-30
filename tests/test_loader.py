"""Tests for data loading utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.loader import (
    BenchmarkData,
    load_all,
    load_domain_taxonomy,
    load_task1_vignettes,
    load_task2_problems,
    load_task3_items,
)

DATA_DIR = Path(__file__).parent.parent / "data"


class TestLoader:
    """Test that the loader functions correctly load and validate data."""

    def test_load_task1_vignettes(self):
        """Loader returns validated Task1Vignette objects."""
        vignettes = load_task1_vignettes(DATA_DIR)
        assert len(vignettes) == 3
        for v in vignettes:
            assert v.vignette_id
            assert v.domain

    def test_load_task2_problems(self):
        """Loader returns validated Task2Problem objects."""
        problems = load_task2_problems(DATA_DIR)
        assert len(problems) == 3
        for p in problems:
            assert p.problem_id
            assert len(p.gold_analogies) >= 2

    def test_load_task3_items(self):
        """Loader returns validated Task3Item objects."""
        items = load_task3_items(DATA_DIR)
        assert len(items) == 3
        for item in items:
            assert item.item_id
            assert item.gold_mapping

    def test_load_domain_taxonomy(self):
        """Loader returns validated DomainTaxonomy."""
        taxonomy = load_domain_taxonomy(DATA_DIR)
        assert len(taxonomy.domains) == 10

    def test_load_all(self):
        """load_all returns a complete BenchmarkData object."""
        data = load_all(DATA_DIR)
        assert isinstance(data, BenchmarkData)
        summary = data.summary()
        assert summary["task1_vignettes"] == 3
        assert summary["task2_problems"] == 3
        assert summary["task3_items"] == 3
        assert summary["domains"] == 10

    def test_load_nonexistent_dir(self):
        """Loading from nonexistent directory returns empty lists."""
        fake_dir = Path("/nonexistent/path/data")
        vignettes = load_task1_vignettes(fake_dir)
        assert vignettes == []

    def test_vignette_ids_unique(self):
        """All vignette IDs are unique."""
        vignettes = load_task1_vignettes(DATA_DIR)
        ids = [v.vignette_id for v in vignettes]
        assert len(ids) == len(set(ids)), "Duplicate vignette IDs found"

    def test_problem_ids_unique(self):
        """All problem IDs are unique."""
        problems = load_task2_problems(DATA_DIR)
        ids = [p.problem_id for p in problems]
        assert len(ids) == len(set(ids)), "Duplicate problem IDs found"

    def test_item_ids_unique(self):
        """All Task 3 item IDs are unique."""
        items = load_task3_items(DATA_DIR)
        ids = [item.item_id for item in items]
        assert len(ids) == len(set(ids)), "Duplicate item IDs found"
