"""Prompt templates for Task 1: Problem Discovery.

Three prompting conditions following Gick & Holyoak's (1980, 1983) experimental design:
- Zero-shot: Bare task instruction with stimulus (no-hint condition)
- Instructed: Task instruction with meta-cognitive hint (hint condition)
- Few-shot: Task instruction with worked exemplar (schema induction condition)
"""

from __future__ import annotations

from typing import Literal

# ---------------------------------------------------------------------------
# Few-shot exemplar (military logistics domain — not in the test set)
# ---------------------------------------------------------------------------

_TASK1_EXEMPLAR = """
=== EXAMPLE ===

The following is a description of a military logistics depot in operation:

Camp Ridgeway is a forward logistics support base serving three infantry battalions operating in a mountainous region. The depot processes approximately 400 supply requests daily across five categories: ammunition, rations, medical supplies, fuel, and spare parts. Requests are submitted electronically through the Joint Logistics Enterprise system and processed by a team of 12 supply specialists on rotating 8-hour shifts.

The depot maintains a 15-day rolling stock for all categories. Resupply convoys arrive every 72 hours from the main support base 180 kilometers away, traveling a single mountain road that is occasionally closed by weather or security concerns. When the road is closed, aerial resupply via CH-47 helicopters is available but can carry only 22 percent of a standard convoy's tonnage.

Each battalion has a designated supply liaison officer who submits requests and coordinates pickup. However, the three battalions operate under different brigade headquarters, each with its own priority-setting authority. When demand exceeds available stock, the depot commander adjudicates between competing requests using operational priority codes, but these codes are assigned by each brigade headquarters independently. Medical supply requests are processed through a separate channel managed by the theater medical command.

The depot recently transitioned from paper-based inventory tracking to a barcode scanning system. Inventory accuracy audits conducted monthly show a 94 percent match rate between system records and physical counts. The facility has climate-controlled storage for medical supplies and a hardened ammunition storage area built to NATO standards.

=== IDENTIFIED PROBLEMS ===

Problem 1: Fragmented priority-setting creates unresolvable allocation conflicts.
Evidence: The three battalions "operate under different brigade headquarters, each with its own priority-setting authority" and the depot commander must "adjudicate between competing requests using operational priority codes" that "are assigned by each brigade headquarters independently." When three independent authorities each set their own priorities, every request can be designated high-priority, rendering the priority system meaningless. The depot commander has no principled basis for choosing between a Priority-1 request from Brigade A and a Priority-1 request from Brigade B, because the codes were calibrated against different scales. This is a coordination failure that produces systematic inefficiency whenever demand exceeds supply.

Problem 2: The single-road supply line creates a fragile, high-variance resupply system with inadequate backup capacity.
Evidence: Resupply convoys use "a single mountain road that is occasionally closed by weather or security concerns" and the aerial backup "can carry only 22 percent of a standard convoy's tonnage." The 15-day rolling stock buffer appears adequate under normal convoy frequency (72-hour cycles yield roughly 5 resupply events per 15-day window), but a single extended road closure could consume the buffer rapidly. With aerial resupply at only 22 percent capacity, even a 5-day road closure would create critical shortages. The system has a single point of failure with an inadequate backup, and the 15-day buffer likely does not account for the heavy-tailed distribution of road closure durations.

Problem 3: Separating medical supply requests from the main logistics channel creates information silos and potential duplication.
Evidence: "Medical supply requests are processed through a separate channel managed by the theater medical command." While this separation may have been designed for clinical oversight, it means the depot commander lacks a unified view of total demand on the depot's resources. Medical supply surges (e.g., after a mass casualty event) would not be visible in the main logistics system, preventing anticipatory adjustment of other supply categories. The separate channel also creates potential for duplication if medical items overlap with general supply categories.

=== END EXAMPLE ===
""".strip()


class Task1Prompts:
    """Prompt factory for Task 1: Problem Discovery."""

    @staticmethod
    def zero_shot(domain: str, scenario_text: str) -> str:
        """Generate zero-shot prompt (no hint, no exemplar).

        Mirrors Gick & Holyoak's no-hint condition: participants receive only
        the target problem with no cues about how to approach it.
        """
        return (
            f"Read the following description of a {domain} system in operation.\n\n"
            f"{scenario_text}\n\n"
            "Identify the most significant problems, inefficiencies, or "
            "structural weaknesses that are not explicitly stated but can be "
            "inferred from the description. For each problem you identify, "
            "explain what evidence in the description supports your inference "
            "and why this problem matters."
        )

    @staticmethod
    def instructed(domain: str, scenario_text: str) -> str:
        """Generate instructed prompt (meta-cognitive hint).

        Mirrors Gick & Holyoak's hint condition: participants are told that
        a prior story might be relevant. Here, we provide a meta-cognitive
        instruction to look for non-obvious structural issues.
        """
        return (
            f"Read the following description of a {domain} system in operation.\n\n"
            f"{scenario_text}\n\n"
            "Identify the most significant problems, inefficiencies, or "
            "structural weaknesses that are not explicitly stated but can be "
            "inferred from the description.\n\n"
            "Important: Look beyond surface-level observations. The most "
            "significant problems in complex systems are often structural — "
            "feedback loops that amplify small issues, misaligned incentives "
            "that cause rational actors to produce collectively irrational "
            "outcomes, information asymmetries that prevent effective "
            "coordination, or resource allocation patterns that create hidden "
            "bottlenecks. Consider how different parts of the system interact "
            "and whether those interactions might produce unintended "
            "consequences.\n\n"
            "For each problem you identify, explain what evidence in the "
            "description supports your inference and why this problem matters."
        )

    @staticmethod
    def few_shot(domain: str, scenario_text: str) -> str:
        """Generate few-shot prompt with worked exemplar (schema induction).

        Mirrors Gick & Holyoak's schema induction condition: participants
        receive two analogous stories and are asked to compare them before
        receiving the target. Here, we provide a complete worked example
        from a different domain (military logistics).
        """
        return (
            "Below is an example of how to analyze a complex operational "
            "system to identify latent problems. Study the example carefully, "
            "then apply the same analytical approach to a new scenario.\n\n"
            f"{_TASK1_EXEMPLAR}\n\n"
            "---\n\n"
            "Now apply the same analytical approach to the following "
            f"description of a {domain} system in operation.\n\n"
            f"{scenario_text}\n\n"
            "Identify the most significant problems, inefficiencies, or "
            "structural weaknesses that are not explicitly stated but can be "
            "inferred from the description. For each problem you identify, "
            "explain what evidence in the description supports your inference "
            "and why this problem matters."
        )

    @staticmethod
    def get_prompt(
        condition: Literal["zero_shot", "instructed", "few_shot"],
        domain: str,
        scenario_text: str,
    ) -> str:
        """Dispatch to the appropriate prompt condition."""
        dispatch = {
            "zero_shot": Task1Prompts.zero_shot,
            "instructed": Task1Prompts.instructed,
            "few_shot": Task1Prompts.few_shot,
        }
        return dispatch[condition](domain, scenario_text)
