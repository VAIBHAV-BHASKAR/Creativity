"""Main benchmark runner for CreativeTransferBench.

Executes all three tasks across all prompting conditions against an LLM API.
Saves raw outputs and runs automated evaluation metrics.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..evaluation.task1_metrics import false_positive_detector, semantic_match_score
from ..evaluation.task2_metrics import (
    domain_distance_score,
    gold_alignment_score,
    structural_mapping_detector,
)
from ..evaluation.task3_metrics import basic_quality_filters
from ..loader import BenchmarkData, load_all
from ..prompts.task1_prompts import Task1Prompts
from ..prompts.task2_prompts import Task2Prompts
from ..prompts.task3_prompts import Task3Prompts


PROMPT_CONDITIONS: list[Literal["zero_shot", "instructed", "few_shot"]] = [
    "zero_shot",
    "instructed",
    "few_shot",
]


@dataclass
class ModelConfig:
    """Configuration for a model to benchmark."""

    provider: Literal["openai", "anthropic"]
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 4096

    def get_api_key(self) -> str:
        """Retrieve API key from environment."""
        env_var = (
            "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"
        )
        key = os.environ.get(env_var, "")
        if not key:
            raise EnvironmentError(f"Set {env_var} environment variable.")
        return key


@dataclass
class RunConfig:
    """Configuration for a benchmark run."""

    models: list[ModelConfig]
    output_dir: Path = Path("outputs")
    data_dir: Path | None = None
    conditions: list[str] = field(
        default_factory=lambda: list(PROMPT_CONDITIONS)
    )
    task3_mode: Literal["pipeline", "standalone"] = "standalone"
    seed: int = 42


class BenchmarkRunner:
    """Execute the CreativeTransferBench benchmark."""

    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.data: BenchmarkData | None = None
        self._clients: dict[str, Any] = {}

    def _get_client(self, model_config: ModelConfig) -> Any:
        """Lazily initialize API clients."""
        key = f"{model_config.provider}:{model_config.model_name}"
        if key not in self._clients:
            if model_config.provider == "openai":
                from openai import OpenAI

                self._clients[key] = OpenAI(api_key=model_config.get_api_key())
            else:
                from anthropic import Anthropic

                self._clients[key] = Anthropic(api_key=model_config.get_api_key())
        return self._clients[key]

    def _query_model(self, model_config: ModelConfig, prompt: str) -> str:
        """Send a prompt to the model and return the response."""
        client = self._get_client(model_config)

        if model_config.provider == "openai":
            response = client.chat.completions.create(
                model=model_config.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=model_config.temperature,
                max_tokens=model_config.max_tokens,
                seed=self.config.seed,
            )
            return response.choices[0].message.content or ""
        else:
            response = client.messages.create(
                model=model_config.model_name,
                max_tokens=model_config.max_tokens,
                temperature=model_config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

    def _setup_output_dir(self, model_config: ModelConfig) -> Path:
        """Create output directory structure for a model run."""
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        model_dir = (
            self.config.output_dir
            / f"{model_config.provider}_{model_config.model_name}"
            / run_id
        )
        for task in ["task1", "task2", "task3"]:
            for condition in self.config.conditions:
                (model_dir / task / condition).mkdir(parents=True, exist_ok=True)
        return model_dir

    def _save_response(
        self,
        output_dir: Path,
        task: str,
        condition: str,
        item_id: str,
        prompt: str,
        response: str,
        metadata: dict,
    ) -> None:
        """Save a model response to disk."""
        result = {
            "item_id": item_id,
            "task": task,
            "condition": condition,
            "prompt": prompt,
            "response": response,
            "metadata": metadata,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        path = output_dir / task / condition / f"{item_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    def run_task1(
        self, model_config: ModelConfig, output_dir: Path
    ) -> list[dict]:
        """Run Task 1 across all conditions and vignettes."""
        assert self.data is not None
        results = []

        for condition in self.config.conditions:
            for vignette in self.data.task1_vignettes:
                prompt = Task1Prompts.get_prompt(
                    condition=condition,
                    domain=vignette.domain.replace("_", " "),
                    scenario_text=vignette.scenario_text,
                )

                response = self._query_model(model_config, prompt)

                self._save_response(
                    output_dir,
                    "task1",
                    condition,
                    vignette.vignette_id,
                    prompt,
                    response,
                    {"domain": vignette.domain},
                )

                # Run automated metrics
                # Split response into predicted problems (heuristic: paragraph split)
                predicted = [
                    p.strip()
                    for p in response.split("\n\n")
                    if len(p.strip()) > 30
                ]

                match_scores = semantic_match_score(
                    predicted, vignette.latent_problems
                )
                fp_flags = false_positive_detector(
                    predicted, vignette.scenario_text
                )

                results.append({
                    "vignette_id": vignette.vignette_id,
                    "condition": condition,
                    "recall": match_scores["recall"],
                    "precision": match_scores["precision"],
                    "f1": match_scores["f1"],
                    "problems_found": len(predicted),
                    "false_positive_count": sum(fp_flags),
                })

        return results

    def run_task2(
        self, model_config: ModelConfig, output_dir: Path
    ) -> list[dict]:
        """Run Task 2 across all conditions and problems."""
        assert self.data is not None
        results = []

        for condition in self.config.conditions:
            for problem in self.data.task2_problems:
                prompt = Task2Prompts.get_prompt(
                    condition=condition,
                    domain=problem.domain.replace("_", " "),
                    problem_statement=problem.problem_statement,
                    context=problem.context,
                )

                response = self._query_model(model_config, prompt)

                self._save_response(
                    output_dir,
                    "task2",
                    condition,
                    problem.problem_id,
                    prompt,
                    response,
                    {"domain": problem.domain},
                )

                # Run automated metrics
                mapping_score = structural_mapping_detector(response)
                alignment = gold_alignment_score(response, problem.gold_analogies)

                results.append({
                    "problem_id": problem.problem_id,
                    "condition": condition,
                    "structural_mapping_score": mapping_score["score"],
                    "gold_alignment_score": alignment["best_match_score"],
                    "best_gold_match": alignment["best_match_analogy_id"],
                    "best_match_distance": alignment["best_match_distance"],
                })

        return results

    def run_task3(
        self, model_config: ModelConfig, output_dir: Path
    ) -> list[dict]:
        """Run Task 3 across all conditions and items."""
        assert self.data is not None
        results = []

        for condition in self.config.conditions:
            for item in self.data.task3_items:
                mapping_text = Task3Prompts.format_gold_mapping(
                    item.gold_mapping.model_dump()
                )

                prompt = Task3Prompts.get_prompt(
                    condition=condition,
                    problem_statement=item.problem_statement,
                    mapping_text=mapping_text,
                )

                response = self._query_model(model_config, prompt)

                self._save_response(
                    output_dir,
                    "task3",
                    condition,
                    item.item_id,
                    prompt,
                    response,
                    {"problem_id": item.problem_id},
                )

                # Run basic automated metrics
                quality = basic_quality_filters(
                    response, item.gold_mapping.source_domain
                )

                results.append({
                    "item_id": item.item_id,
                    "condition": condition,
                    "word_count": quality["word_count"],
                    "source_domain_referenced": quality["source_domain_referenced"],
                    "specificity_score": quality["specificity_score"],
                    "overall_pass": quality["overall_pass"],
                })

        return results

    def run(self) -> dict:
        """Execute the full benchmark.

        Returns:
            Summary dict with per-task, per-condition, per-model scores.
        """
        self.data = load_all(self.config.data_dir)
        all_results = {}

        for model_config in self.config.models:
            model_key = f"{model_config.provider}/{model_config.model_name}"
            output_dir = self._setup_output_dir(model_config)

            print(f"Running benchmark for {model_key}...")
            start = time.time()

            task1_results = self.run_task1(model_config, output_dir)
            task2_results = self.run_task2(model_config, output_dir)
            task3_results = self.run_task3(model_config, output_dir)

            elapsed = time.time() - start

            model_summary = {
                "model": model_key,
                "output_dir": str(output_dir),
                "elapsed_seconds": round(elapsed, 1),
                "task1": task1_results,
                "task2": task2_results,
                "task3": task3_results,
            }

            all_results[model_key] = model_summary

            # Save summary
            summary_path = output_dir / "summary.json"
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(model_summary, f, indent=2, ensure_ascii=False)

            print(f"  Completed in {elapsed:.1f}s. Results: {summary_path}")

        return all_results
