"""Pydantic v2 data schemas for CreativeTransferBench.

Defines validated data models for all three benchmark tasks:
- Task 1: Problem Discovery (vignettes with latent problems)
- Task 2: Cross-Domain Analogical Mapping (problems with gold analogies)
- Task 3: Generative Synthesis (items with evaluation rubrics)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Task 1: Problem Discovery
# ---------------------------------------------------------------------------

class LatentProblem(BaseModel):
    """A single latent problem embedded within a Task 1 vignette."""

    problem_id: str = Field(
        ..., description="Unique identifier, e.g. 'healthcare_001_p1'"
    )
    description: str = Field(
        ..., description="Clear statement of the inferred problem"
    )
    evidence: list[str] = Field(
        ...,
        min_length=1,
        description="Phrases or sentences from the vignette that support this inference",
    )
    difficulty: Literal["obvious", "moderate", "subtle"] = Field(
        ..., description="How easy the problem is to spot"
    )
    category: str = Field(
        ...,
        description=(
            "Problem archetype, e.g. 'resource_mismatch', 'feedback_loop', "
            "'coordination_failure', 'information_asymmetry', 'misaligned_incentives'"
        ),
    )


class Task1Vignette(BaseModel):
    """A complete Task 1 stimulus: scenario text plus ground-truth problems."""

    vignette_id: str = Field(..., description="Unique identifier, e.g. 'healthcare_001'")
    domain: str = Field(..., description="Domain label, e.g. 'healthcare_operations'")
    title: str = Field(..., description="Short descriptive title")
    scenario_text: str = Field(..., description="The 300-500 word vignette")
    word_count: int = Field(..., ge=200, le=600)
    latent_problems: list[LatentProblem] = Field(
        ..., min_length=2, max_length=4
    )
    control_details: list[str] = Field(
        ...,
        min_length=1,
        description="Neutral details included as distractors",
    )
    source_notes: str = Field(
        default="", description="Real-world patterns and literature that inspired this vignette"
    )

    @field_validator("word_count")
    @classmethod
    def validate_word_count(cls, v: int, info) -> int:
        """Ensure word_count is consistent with scenario_text if both provided."""
        if "scenario_text" in (info.data or {}):
            actual = len(info.data["scenario_text"].split())
            # Allow ±10% tolerance for counting differences
            if abs(actual - v) > max(30, int(0.1 * v)):
                raise ValueError(
                    f"Declared word_count {v} differs from actual count {actual} "
                    f"by more than tolerance"
                )
        return v


# ---------------------------------------------------------------------------
# Task 2: Cross-Domain Analogical Mapping
# ---------------------------------------------------------------------------

class StructuralMapping(BaseModel):
    """A single relational correspondence in a Gentner-style structural mapping."""

    source_element: str = Field(
        ..., description="Element or relation in the source (analogy) domain"
    )
    target_element: str = Field(
        ..., description="Corresponding element or relation in the target (problem) domain"
    )
    relationship_type: str = Field(
        ...,
        description=(
            "Type of correspondence: 'functional_role', 'causal_mechanism', "
            "'structural_position', 'process_dynamic', 'constraint_type'"
        ),
    )
    explanation: str = Field(
        ..., description="Why this correspondence holds at a relational level"
    )


class GoldAnalogy(BaseModel):
    """A gold-standard cross-domain analogy with full structural mapping."""

    analogy_id: str = Field(..., description="Unique identifier")
    source_domain: str = Field(
        ..., description="The source domain, e.g. 'ecology', 'fluid_dynamics'"
    )
    source_description: str = Field(
        ..., description="Brief description of the source domain concept"
    )
    distance: Literal["near", "medium", "far"] = Field(
        ...,
        description="Analogical distance: near (surface + structural), medium (some surface), far (purely structural)",
    )
    structural_mappings: list[StructuralMapping] = Field(
        ..., min_length=3, max_length=6
    )
    documented_source: str = Field(
        ...,
        description="Citation or rigorous structural justification for this analogy",
    )
    explanatory_power: str = Field(
        ..., description="What insight does this mapping provide for the target problem?"
    )


class Task2Problem(BaseModel):
    """A complete Task 2 item: problem statement plus gold analogies."""

    problem_id: str = Field(..., description="Unique identifier")
    domain: str = Field(..., description="Problem domain label")
    problem_statement: str = Field(
        ..., description="The well-defined problem (100-200 words)"
    )
    context: str = Field(..., description="Additional context about the domain")
    gold_analogies: list[GoldAnalogy] = Field(
        ..., min_length=0, max_length=3
    )
    source_notes: str = Field(
        default="", description="Literature and real-world grounding"
    )


# ---------------------------------------------------------------------------
# Task 3: Generative Synthesis
# ---------------------------------------------------------------------------

class EvaluationDimension(BaseModel):
    """Rubric for one evaluation dimension with anchor descriptions."""

    dimension: Literal[
        "structural_leverage", "specificity", "novelty", "feasibility"
    ]
    score_1: str = Field(..., description="Anchor description for score 1 (lowest)")
    score_3: str = Field(..., description="Anchor description for score 3 (mid)")
    score_5: str = Field(..., description="Anchor description for score 5 (highest)")


class Task3Item(BaseModel):
    """A complete Task 3 item: problem, gold mapping, and evaluation rubric."""

    item_id: str = Field(..., description="Unique identifier")
    problem_id: str = Field(
        ..., description="Links to the corresponding Task 2 problem"
    )
    problem_statement: str = Field(..., description="The original problem statement")
    gold_mapping: GoldAnalogy = Field(
        ..., description="The provided mapping for standalone evaluation mode"
    )
    evaluation_rubric: list[EvaluationDimension] = Field(
        ..., min_length=4, max_length=4
    )


# ---------------------------------------------------------------------------
# Domain Taxonomy
# ---------------------------------------------------------------------------

class DomainEntry(BaseModel):
    """A single domain in the benchmark taxonomy."""

    domain_id: str
    display_name: str
    description: str
    representative_systems: list[str] = Field(
        ..., description="Concrete example systems within this domain"
    )
    key_structural_features: list[str] = Field(
        ..., description="Structural features that enable cross-domain mapping"
    )


class DomainTaxonomy(BaseModel):
    """The full domain taxonomy used by the benchmark."""

    domains: list[DomainEntry]
    version: str = "0.1.0"


# ---------------------------------------------------------------------------
# Metadata schemas
# ---------------------------------------------------------------------------

class TaskMetadata(BaseModel):
    """Metadata for a task's data directory."""

    task_name: str
    task_description: str
    total_items: int
    domains_covered: list[str]
    difficulty_distribution: dict[str, int] | None = None
    distance_distribution: dict[str, int] | None = None
    version: str = "0.1.0"


# ---------------------------------------------------------------------------
# Evaluation output schemas
# ---------------------------------------------------------------------------

class Task1EvalResult(BaseModel):
    """Evaluation result for a single Task 1 response."""

    vignette_id: str
    prompt_condition: Literal["zero_shot", "instructed", "few_shot"]
    recall: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    f1: float = Field(..., ge=0.0, le=1.0)
    problems_found: int
    false_positive_count: int


class Task2EvalResult(BaseModel):
    """Evaluation result for a single Task 2 response."""

    problem_id: str
    prompt_condition: Literal["zero_shot", "instructed", "few_shot"]
    domain_distance_achieved: float = Field(..., ge=0.0, le=1.0)
    structural_mapping_score: float = Field(..., ge=0.0, le=1.0)
    gold_alignment_score: float = Field(..., ge=0.0, le=1.0)
    best_gold_match: str | None = None


class Task3EvalResult(BaseModel):
    """Evaluation result for a single Task 3 response."""

    item_id: str
    prompt_condition: Literal["zero_shot", "instructed", "few_shot"]
    structural_leverage: float = Field(..., ge=1.0, le=5.0)
    specificity: float = Field(..., ge=1.0, le=5.0)
    novelty: float = Field(..., ge=1.0, le=5.0)
    feasibility: float = Field(..., ge=1.0, le=5.0)
    composite_score: float = Field(..., ge=1.0, le=5.0)
    judge_model: str


class BenchmarkRunResult(BaseModel):
    """Aggregate result for a full benchmark run."""

    model_name: str
    run_id: str
    task1_results: list[Task1EvalResult]
    task2_results: list[Task2EvalResult]
    task3_results: list[Task3EvalResult]
