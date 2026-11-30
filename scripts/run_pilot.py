#!/usr/bin/env python3
"""Pilot evaluation script for CreativeTransferBench.

Runs the 3 existing items across all 3 tasks, all 3 prompting conditions,
against configured models. Saves raw outputs, runs automated metrics,
optionally runs LLM-as-judge for Task 3, and produces a pilot report.

Usage:
    # Run with OpenAI models
    python scripts/run_pilot.py --provider openai --models gpt-4o gpt-4o-mini

    # Run with Anthropic models
    python scripts/run_pilot.py --provider anthropic --models claude-sonnet-4-5-20250929 claude-haiku-4-5-20251001

    # Run with mixed providers (specify per-model)
    python scripts/run_pilot.py --model-specs "openai:gpt-4o" "anthropic:claude-sonnet-4-5-20250929"

    # Include LLM-as-judge evaluation for Task 3
    python scripts/run_pilot.py --provider openai --models gpt-4o --judge openai:gpt-4o

    # Custom output directory
    python scripts/run_pilot.py --provider openai --models gpt-4o --output-dir ./pilot_results

    # Dry run (generate prompts only, no API calls)
    python scripts/run_pilot.py --dry-run

Environment variables:
    OPENAI_API_KEY      Required for OpenAI models
    ANTHROPIC_API_KEY   Required for Anthropic models
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ── Load .env file ──────────────────────────────────────────────────────
def _load_dotenv(path: Path | None = None):
    """Minimal .env loader (no dependency needed)."""
    env_path = path or _PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            # Don't overwrite explicitly set env vars
            if key not in os.environ:
                os.environ[key] = val

_load_dotenv()

from src.evaluation.task1_metrics import (
    false_positive_detector,
    semantic_match_score,
)
from src.evaluation.task2_metrics import (
    domain_distance_score,
    gold_alignment_score,
    structural_mapping_detector,
)
from src.evaluation.task3_metrics import basic_quality_filters
from src.loader import load_all
from src.prompts.task1_prompts import Task1Prompts
from src.prompts.task2_prompts import Task2Prompts
from src.prompts.task3_prompts import Task3Prompts

CONDITIONS = ["zero_shot", "instructed", "few_shot"]


# ---------------------------------------------------------------------------
# API query helpers
# ---------------------------------------------------------------------------

def _query_openai(client, model: str, prompt: str, temperature: float,
                  max_tokens: int, seed: int) -> str:
    """Query OpenAI API with retry on rate-limit (5 RPM donated key).

    Handles reasoning models (o3-mini, o1-mini, etc.) which require
    max_completion_tokens instead of max_tokens and don't support
    temperature or seed.
    """
    is_reasoning = model.startswith("o3") or model.startswith("o1") or model.startswith("o4")
    max_retries = 5
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            }
            if is_reasoning:
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = temperature
                kwargs["seed"] = seed
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower() or "Rate limit" in err_str:
                wait = 30 * (attempt + 1)
                print(f"\n    OpenAI rate limited. Waiting {wait}s ({attempt+1}/{max_retries})...", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"OpenAI: failed after {max_retries} retries (rate limit)")


def _query_anthropic(client, model: str, prompt: str, temperature: float,
                     max_tokens: int) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def _query_google(client, model: str, prompt: str, temperature: float,
                  max_tokens: int) -> str:
    from google import genai
    import google.genai.errors
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return response.text or ""
        except (google.genai.errors.ClientError, google.genai.errors.ServerError) as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                # Short retry for transient limits, fail fast for daily quota
                if attempt < 2:
                    wait = 30 * (attempt + 1)  # 30s, 60s
                else:
                    wait = 60 * (attempt + 1)  # 180s, 240s, 300s
                print(f"\n    Rate limited / server busy. Waiting {wait}s before retry ({attempt+1}/{max_retries})...", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Google: failed after {max_retries} retries (rate limit — likely daily quota exhausted)")


def _query_groq(client, model: str, prompt: str, temperature: float,
                max_tokens: int, seed: int) -> str:
    """Query Groq API (OpenAI-compatible) with retry on rate-limit."""
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower():
                wait = 30 * (attempt + 1)
                print(f"\n    Groq rate limited. Waiting {wait}s ({attempt+1}/{max_retries})...", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Groq: failed after {max_retries} retries (rate limit)")


def _query_deepseek(client, model: str, prompt: str, temperature: float,
                    max_tokens: int, seed: int) -> str:
    """Query DeepSeek API (OpenAI-compatible) with retry.

    Handles deepseek-reasoner which doesn't support temperature/seed.
    """
    is_reasoning = "reasoner" in model
    max_retries = 5
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            }
            if is_reasoning:
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = temperature
                kwargs["seed"] = seed
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower() or "Rate limit" in err_str:
                wait = 30 * (attempt + 1)
                print(f"\n    DeepSeek rate limited. Waiting {wait}s ({attempt+1}/{max_retries})...", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"DeepSeek: failed after {max_retries} retries (rate limit)")


import re as _re
_THINK_RE = _re.compile(r"<think>.*?</think>", _re.DOTALL)


def _strip_thinking_tags(text: str) -> str:
    """Strip <think>...</think> blocks (e.g., Qwen3, DeepSeek-R1) from output."""
    cleaned = _THINK_RE.sub("", text).strip()
    return cleaned if cleaned else text  # fallback to original if everything was stripped


def query_model(provider: str, client, model: str, prompt: str,
                temperature: float = 0.7, max_tokens: int = 4096,
                seed: int = 42) -> str:
    """Send a prompt to a model and return the response text."""
    if provider == "openai":
        raw = _query_openai(client, model, prompt, temperature,
                            max_tokens, seed)
    elif provider == "anthropic":
        raw = _query_anthropic(client, model, prompt, temperature,
                               max_tokens)
    elif provider == "google":
        raw = _query_google(client, model, prompt, temperature,
                            max_tokens)
    elif provider == "groq":
        raw = _query_groq(client, model, prompt, temperature,
                          max_tokens, seed)
    elif provider == "deepseek":
        raw = _query_deepseek(client, model, prompt, temperature,
                              max_tokens, seed)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    return _strip_thinking_tags(raw)


def get_client(provider: str):
    """Create an API client for the given provider."""
    if provider == "openai":
        from openai import OpenAI
        return OpenAI()
    elif provider == "anthropic":
        from anthropic import Anthropic
        return Anthropic()
    elif provider == "google":
        from google import genai
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise EnvironmentError("Set GOOGLE_API_KEY environment variable.")
        return genai.Client(api_key=api_key)
    elif provider == "groq":
        from openai import OpenAI
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise EnvironmentError("Set GROQ_API_KEY environment variable.")
        return OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    elif provider == "deepseek":
        from openai import OpenAI
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise EnvironmentError("Set DEEPSEEK_API_KEY environment variable.")
        return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ---------------------------------------------------------------------------
# Multi-provider failover pool
# ---------------------------------------------------------------------------

class FailoverPool:
    """Manages a chain of provider:model backends with automatic failover.

    When a query hits a rate-limit or transient error on one backend,
    it immediately tries the next one in the chain. If ALL backends
    are exhausted it raises.
    """

    def __init__(self, chain: list[dict], call_delay: float = 3.0):
        """
        Args:
            chain: list of {"provider": str, "model": str} in priority order.
            call_delay: seconds to wait after a successful call.
        """
        self.chain = chain
        self.clients: dict[str, object] = {}  # provider -> client
        self.call_delay = call_delay
        self._current_idx = 0  # preferred backend index
        self._fail_counts: dict[str, int] = {}  # track failures
        self._init_clients()

    def _init_clients(self):
        """Pre-initialize clients for each unique provider in the chain."""
        for entry in self.chain:
            prov = entry["provider"]
            if prov not in self.clients:
                try:
                    self.clients[prov] = get_client(prov)
                    print(f"    [failover] Initialized {prov} client")
                except Exception as e:
                    print(f"    [failover] WARNING: Could not init {prov}: {e}")
                    self.clients[prov] = None

    def _key(self, entry: dict) -> str:
        return f"{entry['provider']}/{entry['model']}"

    def query(self, prompt: str, temperature: float = 0.7,
              max_tokens: int = 4096, seed: int = 42) -> tuple[str, str]:
        """Query with automatic failover.

        Returns:
            (response_text, model_key_used)  e.g. ("...", "groq/llama-3.1-8b-instant")
        """
        errors = []
        # Start from current preferred index, wrap around
        n = len(self.chain)
        for offset in range(n):
            idx = (self._current_idx + offset) % n
            entry = self.chain[idx]
            prov = entry["provider"]
            model = entry["model"]
            mk = self._key(entry)
            client = self.clients.get(prov)
            if client is None:
                continue

            try:
                text = query_model(prov, client, model, prompt,
                                   temperature, max_tokens, seed)
                # Success — keep this as preferred
                if idx != self._current_idx:
                    old = self._key(self.chain[self._current_idx])
                    print(f"\n    [failover] Switched {old} -> {mk}")
                    self._current_idx = idx
                return text, mk
            except Exception as e:
                err_str = str(e)
                is_rate = ("429" in err_str or "rate" in err_str.lower()
                           or "RESOURCE_EXHAUSTED" in err_str
                           or "quota" in err_str.lower())
                if is_rate:
                    self._fail_counts[mk] = self._fail_counts.get(mk, 0) + 1
                    print(f"\n    [failover] {mk} rate-limited (#{self._fail_counts[mk]}), trying next...")
                    errors.append((mk, err_str[:120]))
                    continue
                else:
                    # Non-rate-limit error — still try next
                    print(f"\n    [failover] {mk} error: {err_str[:100]}, trying next...")
                    errors.append((mk, err_str[:120]))
                    continue

        # All backends failed
        summary = "; ".join(f"{mk}: {err}" for mk, err in errors)
        raise RuntimeError(f"All failover backends exhausted: {summary}")

    @property
    def current_model_key(self) -> str:
        return self._key(self.chain[self._current_idx])

    @classmethod
    def from_env(cls, call_delay: float = 3.0) -> "FailoverPool":
        """Build from FAILOVER_CHAIN in .env / environment."""
        chain_str = os.environ.get("FAILOVER_CHAIN", "")
        if not chain_str:
            raise ValueError(
                "Set FAILOVER_CHAIN in .env, e.g.: "
                "groq:llama-3.1-8b-instant,google:gemini-2.0-flash,groq:llama-3.3-70b-versatile"
            )
        chain = []
        for part in chain_str.split(","):
            part = part.strip()
            if ":" not in part:
                continue
            prov, model = part.split(":", 1)
            chain.append({"provider": prov.strip(), "model": model.strip()})
        if not chain:
            raise ValueError(f"Could not parse FAILOVER_CHAIN: {chain_str}")
        print(f"  Failover chain: {[f'{e['provider']}/{e['model']}' for e in chain]}")
        return cls(chain, call_delay=call_delay)


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------

def run_task1(data, model_specs: list[dict], output_dir: Path,
              dry_run: bool = False, seed: int = 42,
              call_delay: float = 8.0,
              failover_pool: FailoverPool | None = None) -> list[dict]:
    """Run Task 1 (Problem Discovery) across all vignettes, conditions, models."""
    results = []
    clients = {}

    for spec in model_specs:
        provider = spec["provider"]
        model = spec["model"]
        model_key = f"{provider}/{model}"

        if not dry_run and not failover_pool and provider not in clients:
            clients[provider] = get_client(provider)

        print(f"\n  Task 1 | Model: {model_key}")

        for condition in CONDITIONS:
            for vignette in data.task1_vignettes:
                # Check for existing output (resume support)
                raw_path = output_dir / model_key / "task1" / condition / f"{vignette.vignette_id}.json"
                if raw_path.exists():
                    print(f"    {condition:12s} | {vignette.vignette_id}... [CACHED]")
                    with open(raw_path, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    response = cached["response"]
                else:
                    prompt = Task1Prompts.get_prompt(
                        condition=condition,
                        domain=vignette.domain.replace("_", " "),
                        scenario_text=vignette.scenario_text,
                    )

                    if dry_run:
                        response = "[DRY RUN] No API call made."
                    else:
                        print(f"    {condition:12s} | {vignette.vignette_id}...", end=" ", flush=True)
                        t0 = time.time()
                        try:
                            if failover_pool:
                                response, used_mk = failover_pool.query(
                                    prompt, seed=seed)
                                if used_mk != model_key:
                                    print(f"[via {used_mk}]", end=" ")
                            else:
                                response = query_model(
                                    provider, clients[provider], model, prompt,
                                    seed=seed,
                                )
                        except Exception as e:
                            print(f"ERROR: {e}")
                            continue
                        elapsed = time.time() - t0
                        print(f"({elapsed:.1f}s, {len(response)} chars)")
                        if call_delay > 0:
                            time.sleep(call_delay)

                    # Save raw output
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_result = {
                        "item_id": vignette.vignette_id,
                        "task": "task1",
                        "condition": condition,
                        "model": model_key,
                        "prompt": prompt,
                        "response": response,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    with open(raw_path, "w", encoding="utf-8") as f:
                        json.dump(raw_result, f, indent=2, ensure_ascii=False)

                # Run automated metrics (skip on dry run)
                if dry_run:
                    results.append({
                        "model": model_key,
                        "vignette_id": vignette.vignette_id,
                        "domain": vignette.domain,
                        "condition": condition,
                        "recall": 0.0, "precision": 0.0, "f1": 0.0,
                        "problems_found": 0, "false_positive_count": 0,
                    })
                    continue

                # Parse response into predicted problems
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

                # Per-difficulty recall
                difficulty_recall = {}
                for diff in ["obvious", "moderate", "subtle"]:
                    gold_diff = [lp for lp in vignette.latent_problems
                                 if lp.difficulty == diff]
                    if gold_diff:
                        diff_match = semantic_match_score(predicted, gold_diff)
                        difficulty_recall[diff] = diff_match["recall"]

                results.append({
                    "model": model_key,
                    "vignette_id": vignette.vignette_id,
                    "domain": vignette.domain,
                    "condition": condition,
                    "recall": match_scores["recall"],
                    "precision": match_scores["precision"],
                    "f1": match_scores["f1"],
                    "problems_found": len(predicted),
                    "false_positive_count": sum(fp_flags),
                    "difficulty_recall": difficulty_recall,
                })

    return results


def run_task2(data, model_specs: list[dict], output_dir: Path,
              dry_run: bool = False, seed: int = 42,
              call_delay: float = 8.0,
              failover_pool: FailoverPool | None = None) -> list[dict]:
    """Run Task 2 (Analogical Mapping) across all problems, conditions, models."""
    results = []
    clients = {}

    for spec in model_specs:
        provider = spec["provider"]
        model = spec["model"]
        model_key = f"{provider}/{model}"

        if not dry_run and not failover_pool and provider not in clients:
            clients[provider] = get_client(provider)

        print(f"\n  Task 2 | Model: {model_key}")

        for condition in CONDITIONS:
            for problem in data.task2_problems:
                # Check for existing output (resume support)
                raw_path = output_dir / model_key / "task2" / condition / f"{problem.problem_id}.json"
                if raw_path.exists():
                    print(f"    {condition:12s} | {problem.problem_id}... [CACHED]")
                    with open(raw_path, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    response = cached["response"]
                else:
                    prompt = Task2Prompts.get_prompt(
                        condition=condition,
                        domain=problem.domain.replace("_", " "),
                        problem_statement=problem.problem_statement,
                        context=problem.context,
                    )

                    if dry_run:
                        response = "[DRY RUN] No API call made."
                    else:
                        print(f"    {condition:12s} | {problem.problem_id}...", end=" ", flush=True)
                        t0 = time.time()
                        try:
                            if failover_pool:
                                response, used_mk = failover_pool.query(
                                    prompt, seed=seed)
                                if used_mk != model_key:
                                    print(f"[via {used_mk}]", end=" ")
                            else:
                                response = query_model(
                                    provider, clients[provider], model, prompt,
                                    seed=seed,
                                )
                        except Exception as e:
                            print(f"ERROR: {e}")
                            continue
                        elapsed = time.time() - t0
                        print(f"({elapsed:.1f}s, {len(response)} chars)")
                        if call_delay > 0:
                            time.sleep(call_delay)

                    # Save raw output
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_result = {
                        "item_id": problem.problem_id,
                        "task": "task2",
                        "condition": condition,
                        "model": model_key,
                        "prompt": prompt,
                        "response": response,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    with open(raw_path, "w", encoding="utf-8") as f:
                        json.dump(raw_result, f, indent=2, ensure_ascii=False)

                if dry_run:
                    results.append({
                        "model": model_key,
                        "problem_id": problem.problem_id,
                        "domain": problem.domain,
                        "condition": condition,
                        "structural_mapping_score": 0.0,
                        "gold_alignment_score": 0.0,
                        "best_match_analogy_id": None,
                        "best_match_distance": None,
                        "all_gold_scores": [],
                    })
                    continue

                # Automated metrics
                mapping_score = structural_mapping_detector(response)
                alignment = gold_alignment_score(response, problem.gold_analogies)

                results.append({
                    "model": model_key,
                    "problem_id": problem.problem_id,
                    "domain": problem.domain,
                    "condition": condition,
                    "structural_mapping_score": mapping_score["score"],
                    "relational_language_count": mapping_score["relational_language_count"],
                    "correspondence_count": mapping_score["correspondence_count"],
                    "higher_order_count": mapping_score["higher_order_count"],
                    "gold_alignment_score": alignment["best_match_score"],
                    "best_match_analogy_id": alignment["best_match_analogy_id"],
                    "best_match_distance": alignment["best_match_distance"],
                    "all_gold_scores": alignment["all_scores"],
                })

    return results


def run_task3(data, model_specs: list[dict], output_dir: Path,
              dry_run: bool = False, seed: int = 42,
              judge_spec: dict | None = None,
              call_delay: float = 8.0,
              failover_pool: FailoverPool | None = None) -> list[dict]:
    """Run Task 3 (Generative Synthesis) across all items, conditions, models."""
    results = []
    clients = {}

    for spec in model_specs:
        provider = spec["provider"]
        model = spec["model"]
        model_key = f"{provider}/{model}"

        if not dry_run and not failover_pool and provider not in clients:
            clients[provider] = get_client(provider)

        print(f"\n  Task 3 | Model: {model_key}")

        for condition in CONDITIONS:
            for item in data.task3_items:
                mapping_text = Task3Prompts.format_gold_mapping(
                    item.gold_mapping.model_dump()
                )

                # Check for existing output (resume support)
                raw_path = output_dir / model_key / "task3" / condition / f"{item.item_id}.json"
                if raw_path.exists():
                    print(f"    {condition:12s} | {item.item_id}... [CACHED]")
                    with open(raw_path, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    response = cached["response"]
                else:
                    prompt = Task3Prompts.get_prompt(
                        condition=condition,
                        problem_statement=item.problem_statement,
                        mapping_text=mapping_text,
                    )

                    if dry_run:
                        response = "[DRY RUN] No API call made."
                    else:
                        print(f"    {condition:12s} | {item.item_id}...", end=" ", flush=True)
                        t0 = time.time()
                        try:
                            if failover_pool:
                                response, used_mk = failover_pool.query(
                                    prompt, seed=seed)
                                if used_mk != model_key:
                                    print(f"[via {used_mk}]", end=" ")
                            else:
                                response = query_model(
                                    provider, clients[provider], model, prompt,
                                    seed=seed,
                                )
                        except Exception as e:
                            print(f"ERROR: {e}")
                            continue
                        elapsed = time.time() - t0
                        print(f"({elapsed:.1f}s, {len(response)} chars)")
                        if call_delay > 0:
                            time.sleep(call_delay)

                    # Save raw output
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_result = {
                        "item_id": item.item_id,
                        "task": "task3",
                        "condition": condition,
                        "model": model_key,
                        "prompt": prompt,
                        "response": response,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    with open(raw_path, "w", encoding="utf-8") as f:
                        json.dump(raw_result, f, indent=2, ensure_ascii=False)

                # Basic quality filters
                quality = basic_quality_filters(
                    response, item.gold_mapping.source_domain
                )

                result_entry = {
                    "model": model_key,
                    "item_id": item.item_id,
                    "problem_id": item.problem_id,
                    "condition": condition,
                    "word_count": quality["word_count"],
                    "source_domain_referenced": quality["source_domain_referenced"],
                    "specificity_score": quality["specificity_score"],
                    "specificity_indicators": quality["specificity_indicators"],
                    "overall_pass": quality["overall_pass"],
                }

                # LLM-as-judge evaluation (optional)
                if judge_spec and not dry_run:
                    judge_scores = _run_judge(
                        judge_spec, item, mapping_text, response
                    )
                    result_entry["judge_scores"] = judge_scores

                results.append(result_entry)

    return results


def _run_judge(judge_spec: dict, item, mapping_text: str,
               response: str) -> dict:
    """Run LLM-as-judge on a single Task 3 response."""
    from src.evaluation.llm_judge import JudgeConfig, LLMJudge

    config = JudgeConfig(
        provider=judge_spec["provider"],
        model=judge_spec["model"],
        temperature=0.0,
    )
    judge = LLMJudge([config])

    judge_results = judge.evaluate_item(
        item_id=item.item_id,
        problem_statement=item.problem_statement,
        gold_mapping_text=mapping_text,
        model_response=response,
        rubric=item.evaluation_rubric,
    )

    if judge_results:
        jr = judge_results[0]
        return {
            "dimension_scores": jr.dimension_scores,
            "dimension_reasoning": jr.dimension_reasoning,
            "composite_score": jr.composite_score,
            "judge_model": jr.judge_model,
        }
    return {}


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_pilot_report(
    task1_results: list[dict],
    task2_results: list[dict],
    task3_results: list[dict],
    output_dir: Path,
) -> dict:
    """Aggregate results into a pilot report and save to disk."""
    import numpy as np

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {},
        "task1": {"raw": task1_results},
        "task2": {"raw": task2_results},
        "task3": {"raw": task3_results},
    }

    # --- Task 1 aggregates ---
    models = sorted(set(r["model"] for r in task1_results))
    t1_summary = {}
    for model in models:
        model_results = [r for r in task1_results if r["model"] == model]
        t1_summary[model] = {
            "overall_f1": float(np.mean([r["f1"] for r in model_results])),
            "overall_recall": float(np.mean([r["recall"] for r in model_results])),
            "overall_precision": float(np.mean([r["precision"] for r in model_results])),
            "by_condition": {},
            "by_difficulty": {},
            "by_domain": {},
        }
        for cond in CONDITIONS:
            cond_results = [r for r in model_results if r["condition"] == cond]
            if cond_results:
                t1_summary[model]["by_condition"][cond] = {
                    "f1": float(np.mean([r["f1"] for r in cond_results])),
                    "recall": float(np.mean([r["recall"] for r in cond_results])),
                    "precision": float(np.mean([r["precision"] for r in cond_results])),
                }
        # By difficulty
        for diff in ["obvious", "moderate", "subtle"]:
            diff_recalls = [
                r["difficulty_recall"].get(diff, 0.0)
                for r in model_results
                if "difficulty_recall" in r and diff in r.get("difficulty_recall", {})
            ]
            if diff_recalls:
                t1_summary[model]["by_difficulty"][diff] = float(np.mean(diff_recalls))
        # By domain
        domains = sorted(set(r["domain"] for r in model_results))
        for domain in domains:
            dom_results = [r for r in model_results if r["domain"] == domain]
            t1_summary[model]["by_domain"][domain] = {
                "f1": float(np.mean([r["f1"] for r in dom_results])),
            }
    report["task1"]["summary"] = t1_summary

    # --- Task 2 aggregates ---
    t2_summary = {}
    for model in models:
        model_results = [r for r in task2_results if r["model"] == model]
        t2_summary[model] = {
            "overall_structural_mapping": float(
                np.mean([r["structural_mapping_score"] for r in model_results])
            ),
            "overall_gold_alignment": float(
                np.mean([r["gold_alignment_score"] for r in model_results])
            ),
            "by_condition": {},
            "by_distance": {},
            "by_domain": {},
        }
        for cond in CONDITIONS:
            cond_results = [r for r in model_results if r["condition"] == cond]
            if cond_results:
                t2_summary[model]["by_condition"][cond] = {
                    "structural_mapping": float(
                        np.mean([r["structural_mapping_score"] for r in cond_results])
                    ),
                    "gold_alignment": float(
                        np.mean([r["gold_alignment_score"] for r in cond_results])
                    ),
                }
        # By distance band
        for dist in ["near", "medium", "far"]:
            dist_results = [
                r for r in model_results
                if r.get("best_match_distance") == dist
            ]
            if dist_results:
                t2_summary[model]["by_distance"][dist] = float(
                    np.mean([r["gold_alignment_score"] for r in dist_results])
                )
        # By domain
        domains = sorted(set(r["domain"] for r in model_results))
        for domain in domains:
            dom_results = [r for r in model_results if r["domain"] == domain]
            t2_summary[model]["by_domain"][domain] = {
                "structural_mapping": float(
                    np.mean([r["structural_mapping_score"] for r in dom_results])
                ),
            }
    report["task2"]["summary"] = t2_summary

    # --- Task 3 aggregates ---
    t3_summary = {}
    for model in models:
        model_results = [r for r in task3_results if r["model"] == model]
        t3_summary[model] = {
            "pass_rate": float(
                np.mean([1.0 if r["overall_pass"] else 0.0 for r in model_results])
            ),
            "avg_specificity": float(
                np.mean([r["specificity_score"] for r in model_results])
            ),
            "avg_word_count": float(
                np.mean([r["word_count"] for r in model_results])
            ),
            "by_condition": {},
        }
        # Judge scores if available
        judged = [r for r in model_results if "judge_scores" in r and r["judge_scores"]]
        if judged:
            dim_scores = {}
            for r in judged:
                for dim, score in r["judge_scores"]["dimension_scores"].items():
                    dim_scores.setdefault(dim, []).append(score)
            t3_summary[model]["judge_scores"] = {
                dim: float(np.mean(scores)) for dim, scores in dim_scores.items()
            }
            composites = [r["judge_scores"]["composite_score"] for r in judged]
            t3_summary[model]["judge_composite"] = float(np.mean(composites))

        for cond in CONDITIONS:
            cond_results = [r for r in model_results if r["condition"] == cond]
            if cond_results:
                cond_entry = {
                    "pass_rate": float(
                        np.mean([1.0 if r["overall_pass"] else 0.0 for r in cond_results])
                    ),
                    "specificity": float(
                        np.mean([r["specificity_score"] for r in cond_results])
                    ),
                }
                judged_cond = [r for r in cond_results
                               if "judge_scores" in r and r["judge_scores"]]
                if judged_cond:
                    composites = [r["judge_scores"]["composite_score"]
                                  for r in judged_cond]
                    cond_entry["judge_composite"] = float(np.mean(composites))
                t3_summary[model]["by_condition"][cond] = cond_entry
    report["task3"]["summary"] = t3_summary

    # --- Cross-task summary ---
    overall = {}
    for model in models:
        overall[model] = {
            "task1_f1": t1_summary.get(model, {}).get("overall_f1", 0.0),
            "task2_structural_mapping": t2_summary.get(model, {}).get(
                "overall_structural_mapping", 0.0
            ),
            "task2_gold_alignment": t2_summary.get(model, {}).get(
                "overall_gold_alignment", 0.0
            ),
            "task3_pass_rate": t3_summary.get(model, {}).get("pass_rate", 0.0),
            "task3_specificity": t3_summary.get(model, {}).get("avg_specificity", 0.0),
        }
        if "judge_composite" in t3_summary.get(model, {}):
            overall[model]["task3_judge_composite"] = t3_summary[model]["judge_composite"]
    report["summary"] = overall

    # Save report
    report_path = output_dir / "pilot_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nPilot report saved to: {report_path}")
    return report


def print_pilot_summary(report: dict) -> None:
    """Print a formatted summary table to stdout."""
    print("\n" + "=" * 80)
    print("CREATIVETRANSFERBENCH PILOT RESULTS")
    print("=" * 80)

    summary = report.get("summary", {})
    if not summary:
        print("No results to display.")
        return

    models = sorted(summary.keys())

    # Header
    print(f"\n{'Model':<40s} {'T1 F1':>8s} {'T2 Map':>8s} {'T2 Align':>8s} {'T3 Pass':>8s} {'T3 Spec':>8s}")
    print("-" * 80)

    for model in models:
        s = summary[model]
        print(
            f"{model:<40s} "
            f"{s.get('task1_f1', 0):.3f}   "
            f"{s.get('task2_structural_mapping', 0):.3f}   "
            f"{s.get('task2_gold_alignment', 0):.3f}   "
            f"{s.get('task3_pass_rate', 0):.3f}   "
            f"{s.get('task3_specificity', 0):.3f}"
        )

    # Condition effect
    print(f"\n{'--- Condition Effect (Task 1 F1) ---':^80s}")
    t1_summary = report.get("task1", {}).get("summary", {})
    if t1_summary:
        print(f"{'Model':<40s} {'Zero-shot':>10s} {'Instructed':>10s} {'Few-shot':>10s}")
        print("-" * 70)
        for model in models:
            by_cond = t1_summary.get(model, {}).get("by_condition", {})
            zs = by_cond.get("zero_shot", {}).get("f1", 0)
            inst = by_cond.get("instructed", {}).get("f1", 0)
            fs = by_cond.get("few_shot", {}).get("f1", 0)
            print(f"{model:<40s} {zs:>10.3f} {inst:>10.3f} {fs:>10.3f}")

    # Difficulty gradient (Task 1)
    print(f"\n{'--- Difficulty Gradient (Task 1 Recall) ---':^80s}")
    if t1_summary:
        print(f"{'Model':<40s} {'Obvious':>10s} {'Moderate':>10s} {'Subtle':>10s}")
        print("-" * 70)
        for model in models:
            by_diff = t1_summary.get(model, {}).get("by_difficulty", {})
            print(
                f"{model:<40s} "
                f"{by_diff.get('obvious', 0):>10.3f} "
                f"{by_diff.get('moderate', 0):>10.3f} "
                f"{by_diff.get('subtle', 0):>10.3f}"
            )

    # Distance effect (Task 2)
    t2_summary = report.get("task2", {}).get("summary", {})
    if t2_summary:
        print(f"\n{'--- Distance Effect (Task 2 Gold Alignment) ---':^80s}")
        print(f"{'Model':<40s} {'Near':>10s} {'Medium':>10s} {'Far':>10s}")
        print("-" * 70)
        for model in models:
            by_dist = t2_summary.get(model, {}).get("by_distance", {})
            print(
                f"{model:<40s} "
                f"{by_dist.get('near', 0):>10.3f} "
                f"{by_dist.get('medium', 0):>10.3f} "
                f"{by_dist.get('far', 0):>10.3f}"
            )

    # Judge scores (Task 3) if available
    t3_summary = report.get("task3", {}).get("summary", {})
    has_judge = any("judge_scores" in t3_summary.get(m, {}) for m in models)
    if has_judge:
        print(f"\n{'--- LLM-as-Judge Scores (Task 3, 1-5 scale) ---':^80s}")
        dims = ["structural_leverage", "specificity", "novelty", "feasibility"]
        header = f"{'Model':<35s}" + "".join(f"{d[:10]:>12s}" for d in dims) + f"{'Composite':>12s}"
        print(header)
        print("-" * len(header))
        for model in models:
            js = t3_summary.get(model, {}).get("judge_scores", {})
            comp = t3_summary.get(model, {}).get("judge_composite", 0)
            vals = "".join(f"{js.get(d, 0):>12.2f}" for d in dims)
            print(f"{model:<35s}{vals}{comp:>12.2f}")

    print("\n" + "=" * 80)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_model_specs(args) -> list[dict]:
    """Parse model specifications from CLI arguments."""
    specs = []

    if args.model_specs:
        for ms in args.model_specs:
            if ":" not in ms:
                raise ValueError(
                    f"Model spec '{ms}' must be in format 'provider:model_name'"
                )
            provider, model = ms.split(":", 1)
            specs.append({"provider": provider, "model": model})
    elif args.provider and args.models:
        for model in args.models:
            specs.append({"provider": args.provider, "model": model})
    else:
        raise ValueError(
            "Specify either --provider + --models, or --model-specs"
        )

    return specs


def parse_judge_spec(args) -> dict | None:
    """Parse judge specification from CLI arguments."""
    if not args.judge:
        return None
    if ":" not in args.judge:
        raise ValueError("--judge must be in format 'provider:model_name'")
    provider, model = args.judge.split(":", 1)
    return {"provider": provider, "model": model}


def main():
    parser = argparse.ArgumentParser(
        description="CreativeTransferBench Pilot Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Model specification (two modes)
    parser.add_argument(
        "--provider", type=str, choices=["openai", "anthropic", "google", "groq"],
        help="API provider (used with --models)"
    )
    parser.add_argument(
        "--models", nargs="+", type=str,
        help="Model names to evaluate (used with --provider)"
    )
    parser.add_argument(
        "--model-specs", nargs="+", type=str,
        help="Model specs in format 'provider:model_name' (alternative to --provider/--models)"
    )

    # Judge
    parser.add_argument(
        "--judge", type=str, default=None,
        help="LLM-as-judge spec in format 'provider:model_name' for Task 3"
    )

    # Output
    parser.add_argument(
        "--output-dir", type=str, default="pilot_outputs",
        help="Base output directory (default: pilot_outputs)"
    )

    # Options
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Generate prompts and save structure without making API calls"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--skip-task", nargs="+", type=int, choices=[1, 2, 3], default=[],
        help="Skip specified task numbers"
    )
    parser.add_argument(
        "--resume-dir", type=str, default=None,
        help="Resume a previous run from this output directory (skips items with existing outputs)"
    )
    parser.add_argument(
        "--call-delay", type=float, default=8.0,
        help="Delay in seconds between successful API calls (default: 8.0)"
    )
    parser.add_argument(
        "--generate-plots", action="store_true",
        help="Generate visualization plots after evaluation"
    )
    parser.add_argument(
        "--failover", action="store_true",
        help="Enable multi-provider failover using FAILOVER_CHAIN from .env. "
             "When a provider hits rate limits, automatically switches to the next."
    )

    args = parser.parse_args()

    # Handle dry-run mode (no models needed)
    if args.dry_run:
        model_specs = [{"provider": "openai", "model": "dry-run-model"}]
    else:
        model_specs = parse_model_specs(args)

    judge_spec = parse_judge_spec(args)

    # Setup
    if args.resume_dir:
        output_dir = Path(args.resume_dir)
        if not output_dir.exists():
            print(f"ERROR: Resume directory does not exist: {output_dir}")
            sys.exit(1)
        run_id = output_dir.name
        print(f"\n*** RESUMING run from {output_dir} ***")
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CreativeTransferBench — Pilot Evaluation")
    print("=" * 60)
    print(f"Run ID:      {run_id}")
    print(f"Models:      {[f'{s['provider']}/{s['model']}' for s in model_specs]}")
    print(f"Judge:       {args.judge or 'None'}")
    print(f"Output:      {output_dir}")
    print(f"Dry run:     {args.dry_run}")
    print(f"Temperature: {args.temperature}")
    print(f"Seed:        {args.seed}")
    print(f"Skip tasks:  {args.skip_task or 'None'}")
    print(f"Failover:    {args.failover}")
    print("=" * 60)

    # Build failover pool if requested
    pool = None
    if args.failover and not args.dry_run:
        pool = FailoverPool.from_env(call_delay=args.call_delay)

    # Load data
    print("\nLoading benchmark data...")
    data = load_all()
    print(f"  Loaded: {data.summary()}")

    # Save run config
    config = {
        "run_id": run_id,
        "model_specs": model_specs,
        "judge_spec": judge_spec,
        "temperature": args.temperature,
        "seed": args.seed,
        "dry_run": args.dry_run,
        "skip_task": args.skip_task,
        "failover": args.failover,
        "data_summary": data.summary(),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Run tasks
    task1_results = []
    task2_results = []
    task3_results = []

    total_start = time.time()

    if 1 not in args.skip_task:
        print("\n--- Task 1: Problem Discovery ---")
        task1_results = run_task1(data, model_specs, output_dir,
                                  dry_run=args.dry_run, seed=args.seed,
                                  call_delay=args.call_delay,
                                  failover_pool=pool)

    if 2 not in args.skip_task:
        print("\n--- Task 2: Analogical Mapping ---")
        task2_results = run_task2(data, model_specs, output_dir,
                                  dry_run=args.dry_run, seed=args.seed,
                                  call_delay=args.call_delay,
                                  failover_pool=pool)

    if 3 not in args.skip_task:
        print("\n--- Task 3: Generative Synthesis ---")
        task3_results = run_task3(data, model_specs, output_dir,
                                  dry_run=args.dry_run, seed=args.seed,
                                  judge_spec=judge_spec,
                                  call_delay=args.call_delay,
                                  failover_pool=pool)

    total_elapsed = time.time() - total_start
    print(f"\nTotal evaluation time: {total_elapsed:.1f}s")

    # Generate report
    report = generate_pilot_report(
        task1_results, task2_results, task3_results, output_dir
    )

    # Print summary
    print_pilot_summary(report)

    # Optionally generate plots
    if args.generate_plots:
        print("\nGenerating visualization plots...")
        try:
            from scripts.generate_plots import generate_all_plots_from_report
            fig_dir = output_dir / "figures"
            generate_all_plots_from_report(report, fig_dir)
            print(f"Plots saved to: {fig_dir}")
        except ImportError:
            print("Could not import generate_plots. Run generate_plots.py separately:")
            print(f"  python scripts/generate_plots.py --report {output_dir / 'pilot_report.json'}")

    print(f"\nAll outputs saved to: {output_dir}")
    return report


if __name__ == "__main__":
    main()
