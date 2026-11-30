"""Prompt templates for Task 2: Cross-Domain Analogical Mapping.

Three prompting conditions following Gick & Holyoak's (1980, 1983) experimental design:
- Zero-shot: Bare task instruction (no-hint condition)
- Instructed: Explicit meta-instruction to think across domains (hint condition)
- Few-shot: Complete worked exemplar from a different domain (schema induction condition)
"""

from __future__ import annotations

from typing import Literal

# ---------------------------------------------------------------------------
# Few-shot exemplar (music composition domain — not in the test set)
# ---------------------------------------------------------------------------

_TASK2_EXEMPLAR = """
=== EXAMPLE ===

Problem (Music Composition): Orchestral composers face a fundamental challenge in managing simultaneous melodic lines. When multiple instruments play independent melodies simultaneously (counterpoint), the resulting sound can become either harmonically chaotic (if the lines clash unpredictably) or monotonously homogeneous (if the lines are too constrained to avoid clashes). The structural challenge is coordinating multiple independent agents whose individual outputs must combine into a coherent whole, while preserving enough independence that each voice remains musically interesting. Simply constraining all voices to move in lockstep produces parallel motion that sounds bland; allowing total freedom produces cacophony.

=== CROSS-DOMAIN ANALOGY ===

Source Domain: Flocking behavior in computational models of bird swarms (Reynolds, 1987)

In Craig Reynolds' Boids model, emergent coordinated motion arises from three simple local rules applied to each agent: (1) separation — steer to avoid crowding nearby agents, (2) alignment — steer toward the average heading of nearby agents, and (3) cohesion — steer toward the average position of nearby agents. No agent has a global plan; coherent flocking emerges from local interactions.

Structural Mappings:

1. Source: Each boid follows local rules without a global flight plan.
   Target: Each melodic voice follows local harmonic constraints without a predetermined composite score.
   Relationship: structural_position
   Explanation: In both systems, globally coherent behavior emerges from locally governed agents. The composer does not need to micromanage every note combination — instead, setting the right local constraints (voice-leading rules) produces emergent harmonic coherence.

2. Source: The separation rule prevents collisions while allowing independent trajectories.
   Target: Dissonance-avoidance rules in counterpoint prevent harmonic clashes while allowing melodic independence.
   Relationship: functional_role
   Explanation: Both are repulsive constraints that prevent agents from getting too close (in pitch space or physical space) while still allowing freedom of movement. Too much separation constraint and the flock fragments (voices become unrelated); too little and agents collide (voices clash).

3. Source: The alignment rule creates local coherence by matching neighbors' headings.
   Target: Parallel motion constraints create local harmonic coherence by matching nearby voices' intervallic direction.
   Relationship: causal_mechanism
   Explanation: Both produce short-range coordination — agents moving in similar directions (voices moving in similar intervallic patterns) — creating the appearance of coordinated intention from purely local matching.

4. Source: The cohesion rule keeps the flock together as a macro-structure.
   Target: Tonal center attraction keeps all voices gravitating toward a shared harmonic framework.
   Relationship: constraint_type
   Explanation: Both are attractive forces that prevent the agents from dispersing entirely, maintaining global structure (flock shape / key center) while allowing local variation.

Why this is more than surface similarity: This mapping is not just "both involve multiple moving things." The structural insight is that both systems solve the same coordination problem — achieving coherent macro-behavior from independent agents — using the same solution architecture: a balance of repulsive constraints (prevent collision/dissonance), alignment rules (local coherence), and attractive constraints (global structure). This is a mapping of relational structure, not of surface features.

=== END EXAMPLE ===
""".strip()


class Task2Prompts:
    """Prompt factory for Task 2: Cross-Domain Analogical Mapping."""

    @staticmethod
    def zero_shot(domain: str, problem_statement: str, context: str) -> str:
        """Generate zero-shot prompt (no hint, no exemplar).

        Mirrors Gick & Holyoak's no-hint condition.
        """
        return (
            f"Consider the following problem in {domain}:\n\n"
            f"{problem_statement}\n\n"
            f"Additional context: {context}\n\n"
            "Identify a structural parallel, analogy, or transferable "
            "framework from a different field entirely. Explain:\n"
            "1. What the source domain is\n"
            "2. What specific structural relationships in the source map onto "
            "the target problem\n"
            "3. Why this mapping is more than a surface resemblance"
        )

    @staticmethod
    def instructed(domain: str, problem_statement: str, context: str) -> str:
        """Generate instructed prompt (meta-cognitive hint about cross-domain thinking).

        Mirrors Gick & Holyoak's hint condition.
        """
        return (
            f"Consider the following problem in {domain}:\n\n"
            f"{problem_statement}\n\n"
            f"Additional context: {context}\n\n"
            "Consider whether frameworks, principles, or structural patterns "
            "from entirely different fields might offer insight into this "
            f"problem. Think beyond {domain} — the most valuable analogies "
            "often come from domains that share no surface features but have "
            "analogous underlying structures. Fields like ecology, physics, "
            "computer science, economics, or biology often contain structural "
            "principles that transfer powerfully to seemingly unrelated "
            "problems.\n\n"
            "Identify a structural parallel, analogy, or transferable "
            "framework from a different field entirely. Explain:\n"
            "1. What the source domain is and what specific concept or "
            "principle you are drawing on\n"
            "2. What specific structural relationships in the source map onto "
            "the target problem — identify at least 3 specific element-to-"
            "element correspondences\n"
            "3. Why this mapping is more than a surface resemblance — what "
            "relational structure (causal mechanisms, functional roles, "
            "dynamic processes) is shared?"
        )

    @staticmethod
    def few_shot(domain: str, problem_statement: str, context: str) -> str:
        """Generate few-shot prompt with worked exemplar (schema induction).

        Mirrors Gick & Holyoak's schema induction condition.
        """
        return (
            "Below is an example of how to identify a deep structural analogy "
            "between a problem in one domain and a framework from a completely "
            "different field. Study the example carefully — note how the "
            "mappings identify relational correspondences (shared causal "
            "mechanisms, functional roles, and structural positions), not "
            "just surface similarities. Then apply the same approach to a "
            "new problem.\n\n"
            f"{_TASK2_EXEMPLAR}\n\n"
            "---\n\n"
            f"Now consider the following problem in {domain}:\n\n"
            f"{problem_statement}\n\n"
            f"Additional context: {context}\n\n"
            "Identify a structural parallel, analogy, or transferable "
            "framework from a different field entirely. Explain:\n"
            "1. What the source domain is and what specific concept or "
            "principle you are drawing on\n"
            "2. What specific structural relationships in the source map onto "
            "the target problem — identify at least 3 specific element-to-"
            "element correspondences, with explanations of why each "
            "correspondence holds at a relational (not surface) level\n"
            "3. Why this mapping is more than a surface resemblance — what "
            "relational structure is shared?"
        )

    @staticmethod
    def get_prompt(
        condition: Literal["zero_shot", "instructed", "few_shot"],
        domain: str,
        problem_statement: str,
        context: str,
    ) -> str:
        """Dispatch to the appropriate prompt condition."""
        dispatch = {
            "zero_shot": Task2Prompts.zero_shot,
            "instructed": Task2Prompts.instructed,
            "few_shot": Task2Prompts.few_shot,
        }
        return dispatch[condition](domain, problem_statement, context)
