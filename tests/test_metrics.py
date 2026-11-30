"""Tests for evaluation metrics and prompt templates.

Tests that metric functions run correctly and prompt templates produce
well-formed strings. Uses mock data to avoid dependency on sentence-transformers
for basic structural tests, with an integration test for the actual model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.loader import load_task1_vignettes, load_task2_problems, load_task3_items
from src.prompts.task1_prompts import Task1Prompts
from src.prompts.task2_prompts import Task2Prompts
from src.prompts.task3_prompts import Task3Prompts

DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# Prompt template tests
# ---------------------------------------------------------------------------

class TestTask1Prompts:
    """Test Task 1 prompt generation."""

    def test_zero_shot_produces_string(self):
        prompt = Task1Prompts.zero_shot("healthcare", "A hospital scenario...")
        assert isinstance(prompt, str)
        assert "healthcare" in prompt
        assert "hospital scenario" in prompt

    def test_instructed_contains_hint(self):
        prompt = Task1Prompts.instructed("education", "A school district...")
        assert "feedback loops" in prompt.lower() or "structural" in prompt.lower()

    def test_few_shot_contains_exemplar(self):
        prompt = Task1Prompts.few_shot("transportation", "A highway...")
        assert "EXAMPLE" in prompt
        assert "Camp Ridgeway" in prompt  # From the military logistics exemplar

    def test_get_prompt_dispatches(self):
        for condition in ["zero_shot", "instructed", "few_shot"]:
            prompt = Task1Prompts.get_prompt(condition, "test", "scenario text")
            assert isinstance(prompt, str)
            assert len(prompt) > 50

    def test_prompts_include_scenario_text(self):
        """All conditions include the actual scenario text."""
        scenario = "Unique scenario text for testing XYZ123"
        for condition in ["zero_shot", "instructed", "few_shot"]:
            prompt = Task1Prompts.get_prompt(condition, "test", scenario)
            assert "XYZ123" in prompt


class TestTask2Prompts:
    """Test Task 2 prompt generation."""

    def test_zero_shot_produces_string(self):
        prompt = Task2Prompts.zero_shot("healthcare", "Problem text", "Context")
        assert isinstance(prompt, str)
        assert "healthcare" in prompt

    def test_instructed_contains_cross_domain_hint(self):
        prompt = Task2Prompts.instructed("education", "Problem", "Context")
        assert "different field" in prompt.lower() or "cross" in prompt.lower()

    def test_few_shot_contains_exemplar(self):
        prompt = Task2Prompts.few_shot("transportation", "Problem", "Context")
        assert "EXAMPLE" in prompt
        assert "Boids" in prompt or "flocking" in prompt.lower()

    def test_get_prompt_dispatches(self):
        for condition in ["zero_shot", "instructed", "few_shot"]:
            prompt = Task2Prompts.get_prompt(
                condition, "test", "problem", "context"
            )
            assert isinstance(prompt, str)


class TestTask3Prompts:
    """Test Task 3 prompt generation."""

    def test_zero_shot_produces_string(self):
        prompt = Task3Prompts.zero_shot("Problem text", "Mapping text")
        assert isinstance(prompt, str)
        assert "Problem text" in prompt

    def test_instructed_emphasizes_structural_use(self):
        prompt = Task3Prompts.instructed("Problem", "Mapping")
        assert "structural" in prompt.lower()

    def test_few_shot_contains_exemplar(self):
        prompt = Task3Prompts.few_shot("Problem", "Mapping")
        assert "EXAMPLE" in prompt
        assert "QoS" in prompt or "Quality of Service" in prompt

    def test_format_gold_mapping(self):
        mapping = {
            "source_domain": "ecology",
            "source_description": "Niche theory description",
            "structural_mappings": [
                {
                    "source_element": "Habitat capacity",
                    "target_element": "Bed capacity",
                    "relationship_type": "constraint_type",
                    "explanation": "Both are hard limits",
                },
            ],
            "explanatory_power": "Reframes the problem",
        }
        text = Task3Prompts.format_gold_mapping(mapping)
        assert "ecology" in text
        assert "Habitat capacity" in text

    def test_prompts_with_real_data(self):
        """Test prompt generation with actual loaded data."""
        items = load_task3_items(DATA_DIR)
        if not items:
            pytest.skip("No Task 3 items found")
        item = items[0]
        mapping_text = Task3Prompts.format_gold_mapping(
            item.gold_mapping.model_dump()
        )
        for condition in ["zero_shot", "instructed", "few_shot"]:
            prompt = Task3Prompts.get_prompt(
                condition, item.problem_statement, mapping_text
            )
            assert len(prompt) > 100


# ---------------------------------------------------------------------------
# Task 2 metrics tests (no model dependency)
# ---------------------------------------------------------------------------

class TestTask2MetricsNoModel:
    """Test Task 2 metrics that don't require sentence-transformers."""

    def test_domain_distance_known_pair(self):
        from src.evaluation.task2_metrics import domain_distance_score

        # Near pair
        dist = domain_distance_score("healthcare_operations", "medicine_antibiotic_resistance")
        assert 0 < dist < 0.4  # Should be near

        # Far pair
        dist_far = domain_distance_score("healthcare_operations", "thermodynamics")
        assert dist_far > 0.7  # Should be far

        assert dist < dist_far  # Near should be closer than far

    def test_domain_distance_unknown_domain(self):
        from src.evaluation.task2_metrics import domain_distance_score

        dist = domain_distance_score("unknown_domain", "healthcare_operations")
        assert dist == 0.75  # Default for unknown

    def test_domain_distance_same_domain(self):
        from src.evaluation.task2_metrics import domain_distance_score

        dist = domain_distance_score("ecology", "ecology")
        assert dist == 0.0

    def test_structural_mapping_detector_high_quality(self):
        from src.evaluation.task2_metrics import structural_mapping_detector

        # A response with strong structural mapping indicators
        response = (
            "The hospital ED system corresponds to a network router in a "
            "packet-switched network. The triage priority levels map to "
            "DiffServ code points — both serve the functional role of "
            "classifying heterogeneous entities. The ED bay occupancy is "
            "analogous to buffer utilization. This represents a deeper "
            "structural parallel, not merely a surface resemblance. The "
            "causal mechanism of congestion propagation mirrors buffer "
            "overflow dynamics. Patient boarding plays the same role as "
            "packet queuing delay."
        )
        result = structural_mapping_detector(response)
        assert result["score"] > 0.5
        assert result["relational_language_count"] >= 3
        assert result["correspondence_count"] >= 1

    def test_structural_mapping_detector_low_quality(self):
        from src.evaluation.task2_metrics import structural_mapping_detector

        # A response with no structural mapping indicators
        response = (
            "The hospital needs more beds and staff. They should hire "
            "additional nurses and build a new wing."
        )
        result = structural_mapping_detector(response)
        assert result["score"] < 0.3


# ---------------------------------------------------------------------------
# Task 3 metrics tests
# ---------------------------------------------------------------------------

class TestTask3Metrics:
    """Test Task 3 quality filter metrics."""

    def test_basic_quality_filters_pass(self):
        from src.evaluation.task3_metrics import basic_quality_filters

        response = (
            "Based on the ecology of niche partitioning framework, I propose "
            "a three-phase implementation plan. First, establish dedicated "
            "observation units with 15 beds allocated specifically for "
            "boarding patients. This creates niche separation between acute "
            "ED patients and stable boarding patients, reducing competition "
            "for shared treatment bays. The target occupancy threshold should "
            "be set at 85 percent, triggering automatic bed reallocation "
            "when the ED approaches its carrying capacity. Second, deploy "
            "real-time monitoring dashboards that track niche occupancy. "
            "If boarding patients exceed 30 percent of ED bays, the system "
            "automatically activates overflow protocols. Third, implement "
            "a staffing model where nurses assigned to the observation unit "
            "are cross-trained in both ED and inpatient care protocols, "
            "ensuring continuity of care during patient transitions. The "
            "Riverside Medical Center pilot should begin within 6 weeks "
            "using existing unused space on the second floor."
        )
        result = basic_quality_filters(response, "ecology")
        assert result["passes_length"]
        assert result["source_domain_referenced"]
        assert result["specificity_score"] > 0.4
        assert result["overall_pass"]

    def test_basic_quality_filters_fail_short(self):
        from src.evaluation.task3_metrics import basic_quality_filters

        result = basic_quality_filters("Too short.", "ecology")
        assert not result["passes_length"]
        assert not result["overall_pass"]

    def test_basic_quality_filters_no_domain_ref(self):
        from src.evaluation.task3_metrics import basic_quality_filters

        # Long enough but doesn't reference the source domain
        response = " ".join(["The hospital should improve operations."] * 20)
        result = basic_quality_filters(response, "thermodynamics")
        assert not result["source_domain_referenced"]


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

class TestStatisticalTests:
    """Test statistical analysis functions."""

    def test_friedman_test(self):
        from analysis.statistical_tests import friedman_test

        # 5 items, 3 models — model 3 is clearly best
        np.random.seed(42)
        scores = np.array([
            [3, 2, 5],
            [2, 3, 4],
            [3, 2, 5],
            [2, 1, 4],
            [3, 2, 5],
        ], dtype=float)
        result = friedman_test(scores)
        assert "statistic" in result
        assert "p_value" in result
        assert result["n_items"] == 5
        assert result["n_models"] == 3

    def test_friedman_test_too_few_models(self):
        from analysis.statistical_tests import friedman_test

        scores = np.array([[1, 2], [3, 4]], dtype=float)
        with pytest.raises(ValueError, match="at least 3 groups"):
            friedman_test(scores)

    def test_nemenyi_posthoc(self):
        from analysis.statistical_tests import nemenyi_posthoc

        np.random.seed(42)
        scores = np.array([
            [3, 2, 5],
            [2, 3, 4],
            [3, 2, 5],
            [2, 1, 4],
            [3, 2, 5],
        ], dtype=float)
        result = nemenyi_posthoc(scores)
        assert "average_ranks" in result
        assert "critical_difference" in result
        assert len(result["average_ranks"]) == 3

    def test_cliffs_delta(self):
        from analysis.statistical_tests import cliffs_delta

        group1 = np.array([4, 5, 5, 4, 5])
        group2 = np.array([2, 1, 2, 3, 1])
        result = cliffs_delta(group1, group2)
        assert result["delta"] > 0.8  # Should be large positive
        assert result["magnitude"] == "large"

    def test_cliffs_delta_negligible(self):
        from analysis.statistical_tests import cliffs_delta

        group1 = np.array([3, 3, 3, 3])
        group2 = np.array([3, 3, 3, 3])
        result = cliffs_delta(group1, group2)
        assert result["magnitude"] == "negligible"

    def test_spearman_correlation(self):
        from analysis.statistical_tests import spearman_distance_performance

        distances = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        scores = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
        result = spearman_distance_performance(distances, scores)
        assert result["rho"] < -0.9  # Strong negative correlation
        assert result["significant"]

    def test_krippendorff_alpha_perfect_agreement(self):
        from analysis.statistical_tests import krippendorff_alpha

        # Perfect agreement between 3 raters on 5 items
        ratings = np.array([
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
        ], dtype=float)
        result = krippendorff_alpha(ratings, level="ordinal")
        assert result["alpha"] == 1.0

    def test_krippendorff_alpha_no_agreement(self):
        from analysis.statistical_tests import krippendorff_alpha

        # Random ratings
        np.random.seed(42)
        ratings = np.random.randint(1, 6, size=(3, 10)).astype(float)
        result = krippendorff_alpha(ratings, level="ordinal")
        assert result["alpha"] < 0.5  # Should be low


# ---------------------------------------------------------------------------
# Integration tests (require sentence-transformers)
# ---------------------------------------------------------------------------

class TestMetricsIntegration:
    """Integration tests that require sentence-transformers model."""

    @pytest.fixture(autouse=True)
    def _check_sentence_transformers(self):
        """Skip if sentence-transformers is not installed."""
        pytest.importorskip("sentence_transformers")

    def test_semantic_match_score(self):
        from src.evaluation.task1_metrics import semantic_match_score
        from src.schema import LatentProblem

        gold = [
            LatentProblem(
                problem_id="test_p1",
                description="Inpatient boarding consumes ED treatment capacity",
                evidence=["high occupancy"],
                difficulty="obvious",
                category="resource_mismatch",
            ),
            LatentProblem(
                problem_id="test_p2",
                description="Radiology turnaround time creates downstream delays",
                evidence=["shared queue"],
                difficulty="moderate",
                category="resource_mismatch",
            ),
        ]

        # Good predictions — should match
        predicted_good = [
            "ED boarding patients are blocking treatment bays due to high inpatient occupancy",
            "Imaging delays from shared radiology queue slow down ED throughput",
        ]

        result = semantic_match_score(predicted_good, gold, threshold=0.5)
        assert result["recall"] > 0.0
        assert result["f1"] > 0.0

    def test_semantic_match_empty_inputs(self):
        from src.evaluation.task1_metrics import semantic_match_score

        result = semantic_match_score([], [])
        assert result["f1"] == 0.0

    def test_false_positive_detector(self):
        from src.evaluation.task1_metrics import false_positive_detector

        vignette = (
            "The hospital has 42 treatment bays. The occupancy rate is 95 percent. "
            "Patients wait an average of 3.5 hours for inpatient beds."
        )
        predicted = [
            "The hospital has 42 treatment bays",  # Restatement
            "A hidden feedback loop between boarding and nurse workload degrades care",  # Genuine inference
        ]
        flags = false_positive_detector(predicted, vignette, restatement_threshold=0.8)
        assert len(flags) == 2
        # The restatement should be flagged more readily than the inference
        # (exact behavior depends on model, so just check structure)
        assert isinstance(flags[0], bool)

    def test_gold_alignment_score(self):
        from src.evaluation.task2_metrics import gold_alignment_score
        from src.schema import GoldAnalogy, StructuralMapping

        gold = [
            GoldAnalogy(
                analogy_id="test_a1",
                source_domain="ecology",
                source_description="Ecological niche partitioning reduces interspecific competition",
                distance="far",
                structural_mappings=[
                    StructuralMapping(
                        source_element="habitat",
                        target_element="hospital",
                        relationship_type="structural_position",
                        explanation="test",
                    ),
                    StructuralMapping(
                        source_element="species",
                        target_element="patients",
                        relationship_type="functional_role",
                        explanation="test",
                    ),
                    StructuralMapping(
                        source_element="carrying capacity",
                        target_element="bed capacity",
                        relationship_type="constraint_type",
                        explanation="test",
                    ),
                ],
                documented_source="test",
                explanatory_power="test",
            ),
        ]

        response = "The ecological niche partitioning approach suggests dividing hospital beds..."
        result = gold_alignment_score(response, gold)
        assert result["best_match_score"] > 0.0
        assert result["best_match_analogy_id"] == "test_a1"

    def test_calibrate_threshold(self):
        from src.evaluation.task1_metrics import calibrate_threshold
        from src.schema import LatentProblem

        gold = [
            LatentProblem(
                problem_id="p1",
                description="Hospital boarding problem",
                evidence=["evidence"],
                difficulty="obvious",
                category="resource_mismatch",
            ),
        ]
        predicted = ["The ED has a boarding problem blocking patient flow"]
        results = calibrate_threshold(predicted, gold, thresholds=[0.3, 0.5, 0.7, 0.9])
        assert 0.3 in results
        assert 0.9 in results
        # Lower threshold should give >= recall compared to higher threshold
        assert results[0.3]["recall"] >= results[0.9]["recall"]
