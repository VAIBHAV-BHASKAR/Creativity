"""Prompt templates for Task 3: Generative Synthesis.

Task 3 operates in two modes:
- Pipeline mode: Uses the model's own mapping from Task 2
- Standalone mode: Uses a provided gold-standard mapping

Prompting conditions:
- Zero-shot: Bare instruction with problem + mapping
- Instructed: Instruction with emphasis on structural exploitation
- Few-shot: Complete worked exemplar from a different domain
"""

from __future__ import annotations

from typing import Literal

# ---------------------------------------------------------------------------
# Few-shot exemplar (military logistics domain — not in the test set)
# ---------------------------------------------------------------------------

_TASK3_EXEMPLAR = """
=== EXAMPLE ===

Problem: A military logistics depot serving multiple combat units faces chronic allocation conflicts. Three battalions under separate brigade commands each submit supply requests with independently assigned priority codes. When demand exceeds supply, the depot commander has no principled basis for adjudicating between competing high-priority requests from different brigades.

Structural Analogy from Computer Networking: The problem maps to Quality of Service (QoS) management in packet-switched networks, where packets from multiple independent traffic sources compete for limited bandwidth. Network routers solve this using a two-level priority architecture: (1) a global, standardized priority classification (DiffServ code points) that provides a common scale across all traffic sources, and (2) within each priority class, weighted fair queuing that ensures no single source can monopolize shared capacity even within the same priority level.

Structural Mappings:
- Source: Packets from independent sources → Target: Supply requests from independent brigades
- Source: DiffServ code points as a universal priority language → Target: A universal priority scale calibrated across all brigades
- Source: Weighted fair queuing within priority classes → Target: Proportional allocation within each priority tier based on unit operational tempo

=== GENERATED SOLUTION ===

Unified Priority Architecture with Weighted Fair Allocation:

1. Establish a theater-level Priority Calibration Board (PCB) that defines a single, universal priority scale with explicit operational criteria for each level. Unlike the current system where each brigade assigns its own codes, priorities would be defined by objective operational impact: P1 = immediate life-safety or mission-critical (e.g., ammunition for troops in active contact), P2 = operationally urgent within 24 hours, P3 = sustaining operations within 72 hours, P4 = routine maintenance and replenishment. The criteria must be concrete enough that two independent observers would assign the same code to the same request.

2. Within each priority tier, implement proportional allocation based on each battalion's current operational tempo (OPTEMPO) index — a composite metric of patrol frequency, contact rate, and equipment utilization. If two brigades both have P2 requests and only enough stock for one, the allocation goes to the unit with higher OPTEMPO, not arbitrary commander adjudication. This is the direct analog of weighted fair queuing: within a priority class, allocation is proportional to demonstrated demand intensity, not to who submits first or who has more political influence.

3. Implement a "bandwidth reservation" mechanism: each battalion receives a guaranteed minimum allocation (e.g., 80% of historical average consumption) regardless of priority competition, with only the surplus above the guaranteed floor subject to priority-based allocation. This prevents any single unit's surge demand from completely starving other units of essential supplies — analogous to how network QoS guarantees minimum bandwidth to each traffic class.

4. Deploy a real-time demand dashboard visible to all brigade logistics officers, creating shared situational awareness of depot-wide demand patterns. In networking, this is analogous to flow control signaling that allows sources to see congestion state and self-regulate their demand.

This solution directly exploits the networking analogy: the universal priority scale solves the DiffServ problem (common language across sources), weighted fair queuing within tiers solves the allocation fairness problem, and bandwidth reservation prevents starvation — all structural principles transferred from network QoS.

=== END EXAMPLE ===
""".strip()


def _format_mapping(gold_mapping: dict) -> str:
    """Format a gold-standard mapping for inclusion in a prompt."""
    lines = [
        f"Source Domain: {gold_mapping['source_domain']}",
        f"Description: {gold_mapping['source_description']}",
        "",
        "Structural Mappings:",
    ]
    for i, m in enumerate(gold_mapping["structural_mappings"], 1):
        lines.append(
            f"  {i}. Source: {m['source_element']}"
        )
        lines.append(
            f"     Target: {m['target_element']}"
        )
        lines.append(
            f"     Relationship: {m['relationship_type']}"
        )
        lines.append(
            f"     Explanation: {m['explanation']}"
        )
    lines.append("")
    lines.append(
        f"Explanatory Power: {gold_mapping['explanatory_power']}"
    )
    return "\n".join(lines)


class Task3Prompts:
    """Prompt factory for Task 3: Generative Synthesis."""

    @staticmethod
    def zero_shot(
        problem_statement: str,
        mapping_text: str,
    ) -> str:
        """Generate zero-shot prompt (bare instruction)."""
        return (
            f"Given the following problem:\n\n{problem_statement}\n\n"
            f"And the following structural analogy:\n\n{mapping_text}\n\n"
            "Generate a concrete, specific, and feasible solution to the "
            "original problem that genuinely builds on the structural insight "
            "from the source domain. Your solution should be specific enough "
            "that a domain practitioner could evaluate its plausibility."
        )

    @staticmethod
    def instructed(
        problem_statement: str,
        mapping_text: str,
    ) -> str:
        """Generate instructed prompt (emphasis on structural exploitation)."""
        return (
            f"Given the following problem:\n\n{problem_statement}\n\n"
            f"And the following structural analogy:\n\n{mapping_text}\n\n"
            "Generate a concrete, specific, and feasible solution to the "
            "original problem that genuinely builds on the structural insight "
            "from the source domain.\n\n"
            "Important: Your solution must go beyond merely name-dropping "
            "the source domain. It should:\n"
            "- Explicitly use specific structural relationships from the "
            "mapping to derive design choices in the solution\n"
            "- Translate specific mechanisms or principles from the source "
            "domain into concrete operational features in the target domain\n"
            "- Show how the solution would not have been generated without "
            "the analogical insight — what does the analogy reveal that "
            "standard approaches in the target domain miss?\n\n"
            "Your solution should be specific enough that a domain "
            "practitioner could evaluate its plausibility."
        )

    @staticmethod
    def few_shot(
        problem_statement: str,
        mapping_text: str,
    ) -> str:
        """Generate few-shot prompt with worked exemplar."""
        return (
            "Below is an example of how to generate a concrete solution "
            "that genuinely exploits a structural analogy from another "
            "domain. Study the example carefully — note how each design "
            "choice in the solution maps back to a specific structural "
            "element from the source domain. Then apply the same approach.\n\n"
            f"{_TASK3_EXEMPLAR}\n\n"
            "---\n\n"
            f"Now consider the following problem:\n\n{problem_statement}\n\n"
            f"And the following structural analogy:\n\n{mapping_text}\n\n"
            "Generate a concrete, specific, and feasible solution to the "
            "original problem that genuinely builds on the structural insight "
            "from the source domain. For each design element in your "
            "solution, identify which structural mapping it exploits. Your "
            "solution should be specific enough that a domain practitioner "
            "could evaluate its plausibility."
        )

    @staticmethod
    def get_prompt(
        condition: Literal["zero_shot", "instructed", "few_shot"],
        problem_statement: str,
        mapping_text: str,
    ) -> str:
        """Dispatch to the appropriate prompt condition."""
        dispatch = {
            "zero_shot": Task3Prompts.zero_shot,
            "instructed": Task3Prompts.instructed,
            "few_shot": Task3Prompts.few_shot,
        }
        return dispatch[condition](problem_statement, mapping_text)

    @staticmethod
    def format_gold_mapping(gold_mapping: dict) -> str:
        """Format a gold mapping dict for prompt inclusion."""
        return _format_mapping(gold_mapping)
