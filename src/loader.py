"""Data loading utilities for CreativeTransferBench.

Loads and validates all benchmark data from JSON files using Pydantic schemas.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schema import (
    DomainTaxonomy,
    Task1Vignette,
    Task2Problem,
    Task3Item,
    TaskMetadata,
)

# Default data directory (relative to project root)
_DEFAULT_DATA_DIR = Path(__file__).parent.parent / "data"


class BenchmarkData:
    """Container for all loaded benchmark data."""

    def __init__(
        self,
        task1_vignettes: list[Task1Vignette],
        task2_problems: list[Task2Problem],
        task3_items: list[Task3Item],
        domain_taxonomy: DomainTaxonomy,
        task1_metadata: TaskMetadata,
        task2_metadata: TaskMetadata,
        task3_metadata: TaskMetadata,
    ) -> None:
        self.task1_vignettes = task1_vignettes
        self.task2_problems = task2_problems
        self.task3_items = task3_items
        self.domain_taxonomy = domain_taxonomy
        self.task1_metadata = task1_metadata
        self.task2_metadata = task2_metadata
        self.task3_metadata = task3_metadata

    def summary(self) -> dict:
        """Return a summary of loaded data."""
        return {
            "task1_vignettes": len(self.task1_vignettes),
            "task2_problems": len(self.task2_problems),
            "task3_items": len(self.task3_items),
            "domains": len(self.domain_taxonomy.domains),
        }


def _load_json(path: Path) -> dict:
    """Load and parse a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_json_dir(directory: Path, model_class: type) -> list:
    """Load all JSON files in a directory, validate with model_class.
    
    Skips files that fail validation with a warning instead of crashing.
    """
    items = []
    if not directory.exists():
        return items
    for json_file in sorted(directory.glob("*.json")):
        data = _load_json(json_file)
        try:
            items.append(model_class.model_validate(data))
        except Exception as e:
            import warnings
            warnings.warn(
                f"Skipping {json_file.name}: validation failed ({e})"
            )
    return items


def load_task1_vignettes(data_dir: Path | None = None) -> list[Task1Vignette]:
    """Load all Task 1 vignettes.

    Args:
        data_dir: Path to the data/ directory. Uses default if None.

    Returns:
        List of validated Task1Vignette objects.
    """
    data_dir = data_dir or _DEFAULT_DATA_DIR
    vignette_dir = data_dir / "task1_problem_discovery" / "vignettes"
    return _load_json_dir(vignette_dir, Task1Vignette)


def load_task2_problems(data_dir: Path | None = None) -> list[Task2Problem]:
    """Load all Task 2 problems.

    Args:
        data_dir: Path to the data/ directory. Uses default if None.

    Returns:
        List of validated Task2Problem objects.
    """
    data_dir = data_dir or _DEFAULT_DATA_DIR
    problem_dir = data_dir / "task2_analogical_mapping" / "problems"
    return _load_json_dir(problem_dir, Task2Problem)


def load_task3_items(data_dir: Path | None = None) -> list[Task3Item]:
    """Load all Task 3 items.

    Args:
        data_dir: Path to the data/ directory. Uses default if None.

    Returns:
        List of validated Task3Item objects.
    """
    data_dir = data_dir or _DEFAULT_DATA_DIR
    item_dir = data_dir / "task3_generative_synthesis" / "items"
    return _load_json_dir(item_dir, Task3Item)


def load_domain_taxonomy(data_dir: Path | None = None) -> DomainTaxonomy:
    """Load the domain taxonomy.

    Args:
        data_dir: Path to the data/ directory. Uses default if None.

    Returns:
        Validated DomainTaxonomy object.
    """
    data_dir = data_dir or _DEFAULT_DATA_DIR
    taxonomy_path = data_dir / "domain_taxonomy.json"
    data = _load_json(taxonomy_path)
    return DomainTaxonomy.model_validate(data)


def load_metadata(task_dir: Path) -> TaskMetadata:
    """Load metadata for a specific task directory.

    Args:
        task_dir: Path to the task directory containing metadata.json.

    Returns:
        Validated TaskMetadata object.
    """
    metadata_path = task_dir / "metadata.json"
    data = _load_json(metadata_path)
    return TaskMetadata.model_validate(data)


def load_all(data_dir: Path | None = None) -> BenchmarkData:
    """Load all benchmark data.

    Args:
        data_dir: Path to the data/ directory. Uses default if None.

    Returns:
        BenchmarkData container with all loaded and validated data.
    """
    data_dir = data_dir or _DEFAULT_DATA_DIR

    return BenchmarkData(
        task1_vignettes=load_task1_vignettes(data_dir),
        task2_problems=load_task2_problems(data_dir),
        task3_items=load_task3_items(data_dir),
        domain_taxonomy=load_domain_taxonomy(data_dir),
        task1_metadata=load_metadata(data_dir / "task1_problem_discovery"),
        task2_metadata=load_metadata(data_dir / "task2_analogical_mapping"),
        task3_metadata=load_metadata(data_dir / "task3_generative_synthesis"),
    )
