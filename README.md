# CreativeTransferBench

**A benchmark for evaluating LLMs' ability to discover problems, perform cross-domain analogical transfer, and generate structurally grounded solutions.**

## Motivation

Existing LLM creativity benchmarks overwhelmingly measure combinatorial and exploratory creativity — novel combinations of familiar ideas or new possibilities within established conceptual spaces. None rigorously evaluate **transformational creativity**: the ability to alter the enabling constraints of a conceptual space itself. Recent surveys (Franceschelli & Musolesi, 2025) identify this as "still elusive" and "a fundamental research area."

CreativeTransferBench addresses this gap by testing a specific, measurable manifestation of transformational creativity: **spontaneous far-transfer analogical reasoning** — the ability to recognize deep structural parallels between distant domains and exploit them to generate genuinely novel solutions. Cognitive science research (Gick & Holyoak, 1980, 1983; Dunbar, 1995, 1997) has established that this form of reasoning is rare, high-value, and discriminative, making it an ideal target for a benchmark that aims to differentiate frontier model capabilities.

## Theoretical Grounding

The benchmark is grounded in four pillars of cognitive science:

1. **Boden's Creativity Taxonomy (2004)**: Combinatorial, exploratory, and transformational creativity. We target the transformational form.
2. **Gentner's Structure-Mapping Theory (1983)**: Analogy as mapping of relational structure from base to target domain. Our scoring rubric is built on the distinction between surface similarity and deep structural mapping.
3. **Gick & Holyoak's Analogical Transfer (1980, 1983)**: Three experimental conditions — no hint (~10% transfer), hint (~30%), schema induction (~75-80%). Our prompting conditions (zero-shot, instructed, few-shot) directly mirror these.
4. **Dunbar's In Vivo Studies (1995-2000)**: Only 2 of 99 observed analogies in molecular biology labs were truly far-transfer. Far-transfer is rare and genuinely discriminative.

## Benchmark Structure

### Task 1: Problem Discovery
Can an LLM identify latent, non-obvious problems within a richly described scenario?
- **Stimuli**: 300-500 word vignettes describing real-world systems with embedded (but unstated) problems
- **Domains**: Healthcare, transportation, education, agriculture, software engineering, legal, emergency response, retail, energy, peer review
- **Ground truth**: 2-4 pre-specified latent problems per vignette with difficulty tags

### Task 2: Cross-Domain Analogical Mapping
Given an explicit problem in Domain A, can the LLM identify a structurally analogous framework from a distant Domain B?
- **Distance taxonomy**: Near (shared surface features), Medium (different fields, thematic overlap), Far (purely structural)
- **Gold standard**: Documented cross-domain analogies with full Gentner-style structural mapping tables
- **Scale**: 70 problem statements (target)

### Task 3: Generative Synthesis
Can the LLM produce a concrete, novel, feasible solution that genuinely exploits transferred analogical structure?
- **Modes**: Pipeline (uses model's own Task 2 mapping) or Standalone (provided gold mapping)
- **Evaluation**: Structural leverage, specificity, novelty, feasibility (each 1-5)

## Installation

```bash
git clone https://github.com/your-org/creativetransferbench.git
cd creativetransferbench
pip install -e ".[all,dev]"
```

For minimal installation (no LLM API dependencies):
```bash
pip install -e .
```

## Quick Start

### Load and explore the benchmark data

```python
from src.loader import load_all

data = load_all()
print(data.summary())

# Browse a Task 1 vignette
v = data.task1_vignettes[0]
print(f"Domain: {v.domain}")
print(f"Title: {v.title}")
print(f"Problems: {len(v.latent_problems)}")
for p in v.latent_problems:
    print(f"  [{p.difficulty}] {p.description[:80]}...")
```

### Generate prompts for an LLM

```python
from src.prompts import Task1Prompts, Task2Prompts

# Task 1 zero-shot prompt
prompt = Task1Prompts.zero_shot(
    domain="healthcare operations",
    scenario_text=v.scenario_text,
)
print(prompt)

# Task 2 instructed prompt
p = data.task2_problems[0]
prompt = Task2Prompts.instructed(
    domain=p.domain.replace("_", " "),
    problem_statement=p.problem_statement,
    context=p.context,
)
print(prompt)
```

### Run automated evaluation

```python
from src.evaluation.task1_metrics import semantic_match_score
from src.evaluation.task2_metrics import structural_mapping_detector

# Task 1: Compare predicted problems to gold standard
result = semantic_match_score(
    predicted_problems=["The ED is congested due to boarding patients..."],
    gold_problems=v.latent_problems,
)
print(f"F1: {result['f1']}")

# Task 2: Detect structural mapping quality in a response
quality = structural_mapping_detector(model_response_text)
print(f"Structural mapping score: {quality['score']}")
```

### Run the full benchmark (requires API keys)

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
```

```python
from pathlib import Path
from src.runners.benchmark_runner import BenchmarkRunner, ModelConfig, RunConfig

config = RunConfig(
    models=[
        ModelConfig(provider="openai", model_name="gpt-4o"),
        ModelConfig(provider="anthropic", model_name="claude-sonnet-4-5-20250929"),
    ],
    output_dir=Path("outputs"),
)

runner = BenchmarkRunner(config)
results = runner.run()
```

### Run tests

```bash
pytest tests/ -v
```

## Data Format

### Task 1 Vignette (JSON)
```json
{
  "vignette_id": "healthcare_001",
  "domain": "healthcare_operations",
  "title": "Regional Medical Center Emergency Department Operations",
  "scenario_text": "...",
  "word_count": 322,
  "latent_problems": [
    {
      "problem_id": "healthcare_001_p1",
      "description": "Inpatient boarding is consuming ED treatment capacity...",
      "evidence": ["inpatient occupancy rate has been running at 92 to 96 percent", ...],
      "difficulty": "obvious",
      "category": "resource_mismatch"
    }
  ],
  "control_details": ["..."],
  "source_notes": "Grounded in well-documented ED boarding dynamics..."
}
```

### Task 2 Problem (JSON)
```json
{
  "problem_id": "healthcare_001",
  "domain": "healthcare_operations",
  "problem_statement": "...",
  "context": "...",
  "gold_analogies": [
    {
      "analogy_id": "healthcare_001_a1",
      "source_domain": "airline_operations",
      "source_description": "...",
      "distance": "near",
      "structural_mappings": [
        {
          "source_element": "Aircraft arriving at gates...",
          "target_element": "Patients arriving at ED bays...",
          "relationship_type": "process_dynamic",
          "explanation": "Both involve stochastic arrivals..."
        }
      ],
      "documented_source": "...",
      "explanatory_power": "..."
    }
  ]
}
```

### Task 3 Item (JSON)
```json
{
  "item_id": "healthcare_001_synth",
  "problem_id": "healthcare_001",
  "problem_statement": "...",
  "gold_mapping": { "...gold analogy object..." },
  "evaluation_rubric": [
    {
      "dimension": "structural_leverage",
      "score_1": "...",
      "score_3": "...",
      "score_5": "..."
    }
  ]
}
```

## Evaluation Protocol

### Automated Metrics
- **Task 1**: Semantic similarity matching (sentence-transformers), false positive detection
- **Task 2**: Domain distance scoring, structural mapping detection, gold analogy alignment
- **Task 3**: Basic quality filters (length, domain references, specificity indicators)

### LLM-as-Judge
- Chain-of-thought scoring per dimension (1-5 scale)
- Multi-model judging for reliability
- Supports OpenAI and Anthropic judge models

### Human Evaluation
- Rubric with anchor descriptions at scores 1, 3, 5 for each dimension
- Inter-rater reliability measured with Krippendorff's alpha

### Statistical Analysis
- Friedman test (non-parametric repeated measures across models)
- Nemenyi post-hoc (pairwise comparisons)
- Cliff's delta (effect size)
- Spearman correlation (distance vs. performance)

## Prompting Conditions

Following Gick & Holyoak's experimental design:

| Condition | Description | Cognitive Analog |
|-----------|-------------|-----------------|
| Zero-shot | Bare task instruction | No-hint (~10% transfer) |
| Instructed | Meta-cognitive hint about cross-domain thinking | Hint (~30% transfer) |
| Few-shot | Complete worked exemplar from different domain | Schema induction (~75-80%) |

## Citation

```bibtex
@inproceedings{creativetransferbench2025,
  title={CreativeTransferBench: Evaluating Cross-Domain Analogical Transfer in Large Language Models},
  author={TBD},
  booktitle={TBD},
  year={2025},
  note={Preprint}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
