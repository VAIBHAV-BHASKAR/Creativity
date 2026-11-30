#!/usr/bin/env python3
"""Multi-model benchmark orchestrator for EMNLP submission.

Runs CreativeTransferBench across all target models from Groq and Google,
handles failures gracefully per-model, produces a combined cross-model
comparison report, and exports EMNLP-ready LaTeX tables.

Available models (Feb 2026):
  Groq (free, open-source):
    - llama-3.1-8b-instant         LLaMA 3.1 8B
    - llama-3.3-70b-versatile      LLaMA 3.3 70B
    - llama-4-scout-17b             LLaMA 4 Scout 17B
    - llama-4-maverick-17b          LLaMA 4 Maverick 109B (MoE)
    - qwen3-32b                     Qwen 3 32B
    - gpt-oss-120b                  GPT-OSS 120B
    - kimi-k2-instruct              Kimi K2
  Google (free tier, proprietary):
    - gemini-2.5-flash              Gemini 2.5 Flash
    - gemini-2.5-flash-lite         Gemini 2.5 Flash Lite

Usage:
    # Run ALL models (full EMNLP benchmark)
    python scripts/run_all_models.py

    # Run specific provider only
    python scripts/run_all_models.py --providers groq
    python scripts/run_all_models.py --providers google

    # Run one or more specific models (substring match)
    python scripts/run_all_models.py --only llama-3.3 qwen3

    # Skip specific models
    python scripts/run_all_models.py --skip kimi maverick

    # No judge evaluation (faster, add judge later)
    python scripts/run_all_models.py --no-judge

    # Resume a previous run
    python scripts/run_all_models.py --resume-dir pilot_outputs/20260214_123456

    # Dry run (preview what would run)
    python scripts/run_all_models.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.run_pilot import (
    _load_dotenv,
    get_client,
    run_task1,
    run_task2,
    run_task3,
    generate_pilot_report,
    print_pilot_summary,
    load_all,
)

_load_dotenv()


# ═══════════════════════════════════════════════════════════════════════
# MODEL MATRIX — all models to benchmark for EMNLP submission
# ═══════════════════════════════════════════════════════════════════════

MODEL_MATRIX = [
    # (provider,  model_id,                                display_name,      family,  size,       delay_s)
    # --- OpenAI: proprietary models (donated key, 5 RPM = 12s delay) ---
    ("openai", "gpt-4.1",                                  "GPT-4.1",         "GPT",   "-",        13),
    ("openai", "gpt-4o-mini",                               "GPT-4o-mini",     "GPT",   "-",        13),
    ("openai", "gpt-4.1-mini",                              "GPT-4.1-mini",    "GPT",   "-",        13),
    ("openai", "o3-mini",                                   "o3-mini",         "o-series","-",       13),
    # --- Groq: open-source models ---
    ("groq",   "llama-3.1-8b-instant",                     "LLaMA-3.1-8B",    "LLaMA", "8B",       3),
    ("groq",   "llama-3.3-70b-versatile",                  "LLaMA-3.3-70B",   "LLaMA", "70B",      4),
    ("groq",   "meta-llama/llama-4-scout-17b-16e-instruct","LLaMA-4-Scout",   "LLaMA", "17B",      3),
    ("groq",   "meta-llama/llama-4-maverick-17b-128e-instruct","LLaMA-4-Maverick","LLaMA","109B-MoE",4),
    ("groq",   "qwen/qwen3-32b",                           "Qwen-3-32B",      "Qwen",  "32B",      4),
    ("groq",   "openai/gpt-oss-120b",                      "GPT-OSS-120B",    "GPT",   "120B",     5),
    ("groq",   "moonshotai/kimi-k2-instruct",              "Kimi-K2",         "Kimi",  "~1T-MoE",  4),
    # --- Google: proprietary models ---
    ("google", "gemini-2.5-flash",                         "Gemini-2.5-Flash","Gemini", "-",        5),
    ("google", "gemini-2.5-flash-lite",                    "Gemini-2.5-Lite", "Gemini", "-",        5),
    # --- DeepSeek: proprietary models ---
    ("deepseek", "deepseek-chat",                          "DeepSeek-V3",     "DeepSeek","685B-MoE", 3),
    ("deepseek", "deepseek-reasoner",                      "DeepSeek-R1",     "DeepSeek","685B-MoE", 5),
]

# Judge model — used for Task 3 LLM-as-judge evaluation.
# Using Google Gemini as judge to avoid self-evaluation bias
# (since many test models are open-source hosted on Groq).
DEFAULT_JUDGE = "google:gemini-2.5-flash"


def _model_key(provider: str, model_id: str) -> str:
    return f"{provider}/{model_id}"


def _sanitize_dir_name(model_key: str) -> str:
    """Make model key safe for directory names on Windows."""
    return model_key.replace(":", "_")


# ═══════════════════════════════════════════════════════════════════════
# ORCHESTRATION
# ═══════════════════════════════════════════════════════════════════════

def filter_models(
    matrix: list[tuple],
    providers: list[str] | None = None,
    only: list[str] | None = None,
    skip: list[str] | None = None,
) -> list[tuple]:
    """Filter MODEL_MATRIX by provider, include, or exclude patterns."""
    result = list(matrix)

    if providers:
        result = [m for m in result if m[0] in providers]

    if only:
        filtered = []
        for m in result:
            if any(pat.lower() in m[1].lower() or pat.lower() in m[2].lower()
                   for pat in only):
                filtered.append(m)
        result = filtered

    if skip:
        result = [
            m for m in result
            if not any(pat.lower() in m[1].lower() or pat.lower() in m[2].lower()
                       for pat in skip)
        ]

    return result


def run_benchmark(
    models: list[tuple],
    output_dir: Path,
    judge_spec: dict | None,
    seed: int = 42,
    dry_run: bool = False,
) -> dict:
    """Run the full benchmark across all specified models.

    Args:
        models: Filtered MODEL_MATRIX entries.
        output_dir: Shared output directory for all models.
        judge_spec: {"provider": ..., "model": ...} for Task 3 judge, or None.
        seed: Random seed.
        dry_run: If True, only show what would run.

    Returns:
        Combined pilot report dict.
    """
    # Load data once
    print("\nLoading benchmark data...")
    data = load_all()
    print(f"  Loaded: {data.summary()}")
    n_items = len(data.task1_vignettes)
    calls_per_model = n_items * 3 * 3  # items x tasks x conditions
    judge_calls = n_items * 3 if judge_spec else 0  # items x conditions
    total_calls = (calls_per_model + judge_calls) * len(models)

    print(f"\n{'=' * 70}")
    print(f"  MULTI-MODEL BENCHMARK — {len(models)} models")
    print(f"{'=' * 70}")
    print(f"  Items per task:   {n_items}")
    print(f"  Calls per model:  {calls_per_model} eval + {judge_calls} judge = {calls_per_model + judge_calls}")
    print(f"  Total API calls:  {total_calls}")
    print(f"  Judge:            {judge_spec or 'None'}")
    print(f"  Output:           {output_dir}")
    print(f"\n  Models:")
    for i, (prov, mid, dname, fam, sz, dly) in enumerate(models, 1):
        mk = _model_key(prov, mid)
        print(f"    {i:2d}. {dname:<22s}  ({mk}, {fam} {sz}, {dly}s delay)")
    print(f"{'=' * 70}")

    if dry_run:
        print("\n  [DRY RUN] — no API calls will be made.")
        return {}

    # Pre-initialize clients to fail fast if keys are missing
    clients = {}
    for prov, mid, dname, fam, sz, dly in models:
        if prov not in clients:
            try:
                clients[prov] = get_client(prov)
                print(f"  [OK] {prov} client initialized")
            except Exception as e:
                print(f"  [FAIL] {prov} client: {e}")
                print(f"         Models from {prov} will be SKIPPED.")

    # Initialize judge client
    if judge_spec:
        jprov = judge_spec["provider"]
        if jprov not in clients:
            try:
                clients[jprov] = get_client(jprov)
                print(f"  [OK] Judge client ({jprov}) initialized")
            except Exception as e:
                print(f"  [FAIL] Judge client ({jprov}): {e}")
                print(f"         Judge evaluation will be SKIPPED.")
                judge_spec = None

    # Track results across all models
    all_t1_results = []
    all_t2_results = []
    all_t3_results = []
    model_status = {}

    total_start = time.time()

    for idx, (prov, mid, dname, fam, sz, dly) in enumerate(models, 1):
        mk = _model_key(prov, mid)
        model_specs = [{"provider": prov, "model": mid}]

        print(f"\n{'━' * 70}")
        print(f"  MODEL {idx}/{len(models)}: {dname}  ({mk})")
        print(f"{'━' * 70}")

        # Skip if provider client failed
        if prov not in clients or clients[prov] is None:
            print(f"  SKIPPED — {prov} client not available")
            model_status[mk] = {"status": "skipped", "reason": "client_init_failed"}
            continue

        model_start = time.time()

        try:
            # Task 1
            print(f"\n  --- Task 1: Problem Discovery ---")
            t1 = run_task1(
                data, model_specs, output_dir,
                dry_run=False, seed=seed, call_delay=dly,
            )
            all_t1_results.extend(t1)

            # Task 2
            print(f"\n  --- Task 2: Analogical Mapping ---")
            t2 = run_task2(
                data, model_specs, output_dir,
                dry_run=False, seed=seed, call_delay=dly,
            )
            all_t2_results.extend(t2)

            # Task 3
            print(f"\n  --- Task 3: Generative Synthesis ---")
            t3 = run_task3(
                data, model_specs, output_dir,
                dry_run=False, seed=seed,
                judge_spec=judge_spec,
                call_delay=dly,
            )
            all_t3_results.extend(t3)

            elapsed = time.time() - model_start
            model_status[mk] = {
                "status": "success",
                "elapsed_seconds": round(elapsed, 1),
                "t1_count": len(t1),
                "t2_count": len(t2),
                "t3_count": len(t3),
            }
            print(f"\n  [OK] {dname} completed in {elapsed:.0f}s")

        except KeyboardInterrupt:
            print(f"\n  [INTERRUPTED] Saving partial results...")
            model_status[mk] = {"status": "interrupted"}
            break

        except Exception as e:
            elapsed = time.time() - model_start
            print(f"\n  [FAILED] {dname} after {elapsed:.0f}s: {e}")
            model_status[mk] = {"status": "failed", "error": str(e)[:200]}
            continue

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print(f"  BENCHMARK COMPLETE — {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print(f"{'=' * 70}")

    # Print model status summary
    print(f"\n  Model Status:")
    for mk, st in model_status.items():
        status = st["status"]
        extra = f" ({st.get('elapsed_seconds', '?')}s)" if status == "success" else ""
        if status == "failed":
            extra = f" — {st.get('error', '')[:60]}"
        icon = {"success": "OK", "failed": "FAIL", "skipped": "SKIP", "interrupted": "INT"}
        print(f"    [{icon.get(status, '?'):4s}] {mk}{extra}")

    # Generate combined report
    print(f"\n  Generating combined report...")
    report = generate_pilot_report(
        all_t1_results, all_t2_results, all_t3_results, output_dir
    )

    # Add orchestrator metadata
    report["orchestrator"] = {
        "total_models": len(models),
        "total_elapsed_seconds": round(total_elapsed, 1),
        "model_status": model_status,
        "judge": judge_spec,
        "seed": seed,
    }

    # Save enriched report
    report_path = output_dir / "pilot_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    # Print comparison summary
    print_pilot_summary(report)

    # Generate LaTeX table
    latex_path = output_dir / "emnlp_table.tex"
    generate_latex_table(report, models, latex_path)

    # Generate comparison plots
    try:
        from scripts.generate_plots import generate_all_plots_from_report
        fig_dir = output_dir / "figures"
        generate_all_plots_from_report(report, fig_dir)
        print(f"\n  Plots saved to: {fig_dir}")
    except Exception as e:
        print(f"\n  Plot generation failed: {e}")

    # Save run config
    config = {
        "run_id": output_dir.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_matrix": [
            {"provider": p, "model": m, "display": d, "family": f, "size": s}
            for p, m, d, f, s, _ in models
        ],
        "judge": judge_spec,
        "seed": seed,
        "model_status": model_status,
        "total_elapsed_seconds": round(total_elapsed, 1),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n  All outputs: {output_dir}")
    return report


# ═══════════════════════════════════════════════════════════════════════
# LATEX TABLE GENERATION
# ═══════════════════════════════════════════════════════════════════════

def generate_latex_table(
    report: dict,
    models: list[tuple],
    output_path: Path,
) -> None:
    """Generate EMNLP-ready LaTeX comparison table.

    Table format:
        Model | Family | Size | T1-F1 | T2-Map | T2-Align | T3-Pass | T3-Spec | Judge
    """
    summary = report.get("summary", {})
    if not summary:
        print("  No results for LaTeX table.")
        return

    # Build lookup: model_key -> (display, family, size)
    model_info = {}
    for prov, mid, dname, fam, sz, _ in models:
        mk = _model_key(prov, mid)
        model_info[mk] = (dname, fam, sz)

    # Check if judge scores are available
    t3_summary = report.get("task3", {}).get("summary", {})
    has_judge = any(
        "judge_composite" in t3_summary.get(mk, {})
        for mk in summary.keys()
    )

    # Find best score in each column for bolding
    cols = [
        ("task1_f1", True),
        ("task2_structural_mapping", True),
        ("task2_gold_alignment", True),
        ("task3_pass_rate", True),
        ("task3_specificity", True),
    ]
    if has_judge:
        cols.append(("task3_judge_composite", True))

    best = {}
    for col, higher_better in cols:
        scores = [summary[mk].get(col, 0.0) for mk in summary.keys()]
        if scores:
            best[col] = max(scores) if higher_better else min(scores)

    # Build LaTeX
    n_cols = 8 + (1 if has_judge else 0)
    col_spec = "l" + "l" * 2 + "r" * (n_cols - 3)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{CreativeTransferBench results across {len(summary)} models. "
        r"Bold indicates best score per metric. T1=Problem Discovery, "
        r"T2=Analogical Mapping, T3=Generative Synthesis.}",
        r"\label{tab:main-results}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]

    # Header
    header_parts = [
        r"\textbf{Model}",
        r"\textbf{Family}",
        r"\textbf{Size}",
        r"\textbf{T1-F1}",
        r"\textbf{T2-Map}",
        r"\textbf{T2-Align}",
        r"\textbf{T3-Pass}",
        r"\textbf{T3-Spec}",
    ]
    if has_judge:
        header_parts.append(r"\textbf{Judge}")
    lines.append(" & ".join(header_parts) + r" \\")
    lines.append(r"\midrule")

    # Sort models by family, then size
    sorted_keys = sorted(
        summary.keys(),
        key=lambda mk: (
            model_info.get(mk, ("", "", ""))[1],  # family
            model_info.get(mk, ("", "", ""))[2],  # size
            mk,
        ),
    )

    prev_family = None
    for mk in sorted_keys:
        s = summary[mk]
        info = model_info.get(mk, (mk.split("/")[-1], "?", "?"))
        dname, fam, sz = info

        # Add midrule between families
        if prev_family and fam != prev_family:
            lines.append(r"\midrule")
        prev_family = fam

        def _fmt(val: float, col_name: str, decimals: int = 3) -> str:
            formatted = f"{val:.{decimals}f}"
            if col_name in best and abs(val - best[col_name]) < 1e-6:
                return rf"\textbf{{{formatted}}}"
            return formatted

        parts = [
            dname.replace("_", r"\_"),
            fam,
            sz,
            _fmt(s.get("task1_f1", 0), "task1_f1"),
            _fmt(s.get("task2_structural_mapping", 0), "task2_structural_mapping"),
            _fmt(s.get("task2_gold_alignment", 0), "task2_gold_alignment"),
            _fmt(s.get("task3_pass_rate", 0), "task3_pass_rate"),
            _fmt(s.get("task3_specificity", 0), "task3_specificity"),
        ]
        if has_judge:
            parts.append(
                _fmt(s.get("task3_judge_composite", 0), "task3_judge_composite", 2)
            )

        lines.append(" & ".join(parts) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    latex_str = "\n".join(lines)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex_str)

    print(f"\n  LaTeX table saved to: {output_path}")
    print(f"  Preview:")
    print(f"  {'─' * 60}")
    # Print a plain-text preview too
    _print_comparison_table(report, models)


def _print_comparison_table(report: dict, models: list[tuple]) -> None:
    """Print a formatted comparison table to stdout."""
    summary = report.get("summary", {})
    model_info = {}
    for prov, mid, dname, fam, sz, _ in models:
        mk = _model_key(prov, mid)
        model_info[mk] = (dname, fam, sz)

    t3_summary = report.get("task3", {}).get("summary", {})
    has_judge = any(
        "judge_composite" in t3_summary.get(mk, {})
        for mk in summary.keys()
    )

    # Header
    hdr = f"  {'Model':<22s} {'Family':<8s} {'Size':<10s} {'T1-F1':>7s} {'T2-Map':>7s} {'T2-Aln':>7s} {'T3-Pas':>7s} {'T3-Spc':>7s}"
    if has_judge:
        hdr += f" {'Judge':>7s}"
    print(hdr)
    print(f"  {'─' * (len(hdr) - 2)}")

    sorted_keys = sorted(
        summary.keys(),
        key=lambda mk: (model_info.get(mk, ("", "", ""))[1], mk),
    )

    for mk in sorted_keys:
        s = summary[mk]
        info = model_info.get(mk, (mk.split("/")[-1], "?", "?"))
        dname, fam, sz = info
        row = (
            f"  {dname:<22s} {fam:<8s} {sz:<10s} "
            f"{s.get('task1_f1', 0):>7.3f} "
            f"{s.get('task2_structural_mapping', 0):>7.3f} "
            f"{s.get('task2_gold_alignment', 0):>7.3f} "
            f"{s.get('task3_pass_rate', 0):>7.3f} "
            f"{s.get('task3_specificity', 0):>7.3f}"
        )
        if has_judge:
            row += f" {s.get('task3_judge_composite', 0):>7.2f}"
        print(row)


# ═══════════════════════════════════════════════════════════════════════
# CONDITION & DIFFICULTY LATEX TABLES
# ═══════════════════════════════════════════════════════════════════════

def generate_analysis_tables(report: dict, models: list[tuple], output_dir: Path) -> None:
    """Generate supplementary LaTeX tables for condition/difficulty/distance effects."""
    model_info = {}
    for prov, mid, dname, fam, sz, _ in models:
        mk = _model_key(prov, mid)
        model_info[mk] = (dname, fam, sz)

    # --- Table: Condition Effect on Task 1 ---
    t1_sum = report.get("task1", {}).get("summary", {})
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Effect of prompting condition on Task 1 (Problem Discovery) F1.}",
        r"\label{tab:condition-effect}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Zero-shot} & \textbf{Instructed} & \textbf{Few-shot} \\",
        r"\midrule",
    ]
    for mk in sorted(t1_sum.keys()):
        dname = model_info.get(mk, (mk,))[0]
        bc = t1_sum[mk].get("by_condition", {})
        zs = bc.get("zero_shot", {}).get("f1", 0)
        inst = bc.get("instructed", {}).get("f1", 0)
        fs = bc.get("few_shot", {}).get("f1", 0)
        lines.append(
            f"{dname} & {zs:.3f} & {inst:.3f} & {fs:.3f} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_dir / "condition_effect_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # --- Table: Difficulty Gradient ---
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Task 1 recall by problem difficulty level.}",
        r"\label{tab:difficulty-gradient}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Obvious} & \textbf{Moderate} & \textbf{Subtle} \\",
        r"\midrule",
    ]
    for mk in sorted(t1_sum.keys()):
        dname = model_info.get(mk, (mk,))[0]
        bd = t1_sum[mk].get("by_difficulty", {})
        ob = bd.get("obvious", 0)
        mod = bd.get("moderate", 0)
        sub = bd.get("subtle", 0)
        lines.append(
            f"{dname} & {ob:.3f} & {mod:.3f} & {sub:.3f} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_dir / "difficulty_gradient_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # --- Table: Distance Effect ---
    t2_sum = report.get("task2", {}).get("summary", {})
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Task 2 gold alignment by analogical distance band.}",
        r"\label{tab:distance-effect}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Near} & \textbf{Medium} & \textbf{Far} \\",
        r"\midrule",
    ]
    for mk in sorted(t2_sum.keys()):
        dname = model_info.get(mk, (mk,))[0]
        bd = t2_sum[mk].get("by_distance", {})
        near = bd.get("near", 0)
        med = bd.get("medium", 0)
        far = bd.get("far", 0)
        lines.append(
            f"{dname} & {near:.3f} & {med:.3f} & {far:.3f} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_dir / "distance_effect_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  Analysis tables saved to: {output_dir}")


# ═══════════════════════════════════════════════════════════════════════
# REPORT-ONLY MODE (re-aggregate from cached results)
# ═══════════════════════════════════════════════════════════════════════

def regenerate_report(output_dir: Path, models: list[tuple], judge_spec: dict | None) -> dict:
    """Re-read all cached results and regenerate combined report.

    Useful when adding new models to an existing run.
    """
    print(f"\n  Regenerating report from cached results in: {output_dir}")
    data = load_all()

    all_t1, all_t2, all_t3 = [], [], []

    for prov, mid, dname, fam, sz, dly in models:
        model_specs = [{"provider": prov, "model": mid}]
        mk = _model_key(prov, mid)

        # Check if this model has any cached results
        test_path = output_dir / mk
        if not test_path.exists():
            print(f"    {dname}: no cached results, skipping")
            continue

        print(f"    {dname}: loading cached results...", end=" ")

        try:
            t1 = run_task1(data, model_specs, output_dir,
                           dry_run=False, seed=42, call_delay=0)
            t2 = run_task2(data, model_specs, output_dir,
                           dry_run=False, seed=42, call_delay=0)
            t3 = run_task3(data, model_specs, output_dir,
                           dry_run=False, seed=42,
                           judge_spec=None,  # Don't re-judge
                           call_delay=0)
            all_t1.extend(t1)
            all_t2.extend(t2)
            all_t3.extend(t3)
            print(f"{len(t1)}+{len(t2)}+{len(t3)} results")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

    try:
        report = generate_pilot_report(all_t1, all_t2, all_t3, output_dir)
    except Exception as e:
        import traceback
        print(f"\n!!! ERROR in generate_pilot_report: {e}")
        traceback.print_exc()
        return {}

    try:
        print_pilot_summary(report)
    except Exception as e:
        import traceback
        print(f"\n!!! ERROR in print_pilot_summary: {e}")
        traceback.print_exc()

    try:
        latex_path = output_dir / "emnlp_table.tex"
        generate_latex_table(report, models, latex_path)
    except Exception as e:
        import traceback
        print(f"\n!!! ERROR in generate_latex_table: {e}")
        traceback.print_exc()

    try:
        generate_analysis_tables(report, models, output_dir)
    except Exception as e:
        import traceback
        print(f"\n!!! ERROR in generate_analysis_tables: {e}")
        traceback.print_exc()

    return report


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Run CreativeTransferBench across all models for EMNLP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--providers", nargs="+", type=str,
        help="Only run models from these providers (groq, google, anthropic)"
    )
    parser.add_argument(
        "--only", nargs="+", type=str,
        help="Only run models matching these substrings"
    )
    parser.add_argument(
        "--skip", nargs="+", type=str,
        help="Skip models matching these substrings"
    )
    parser.add_argument(
        "--judge", type=str, default=DEFAULT_JUDGE,
        help=f"Judge model for Task 3 (default: {DEFAULT_JUDGE})"
    )
    parser.add_argument(
        "--no-judge", action="store_true",
        help="Skip LLM-as-judge evaluation (faster)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="pilot_outputs",
        help="Base output directory (default: pilot_outputs)"
    )
    parser.add_argument(
        "--resume-dir", type=str, default=None,
        help="Resume from a previous run directory"
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Only regenerate report from cached results (no API calls)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview models and estimated calls without running"
    )

    args = parser.parse_args()

    # Filter models
    models = filter_models(
        MODEL_MATRIX,
        providers=args.providers,
        only=args.only,
        skip=args.skip,
    )

    if not models:
        print("No models selected! Check --providers/--only/--skip filters.")
        sys.exit(1)

    # Parse judge
    judge_spec = None
    if not args.no_judge and args.judge:
        if ":" not in args.judge:
            print("--judge must be in format 'provider:model_name'")
            sys.exit(1)
        jprov, jmodel = args.judge.split(":", 1)
        judge_spec = {"provider": jprov, "model": jmodel}

    # Setup output directory
    if args.resume_dir:
        output_dir = Path(args.resume_dir)
        if not output_dir.exists():
            print(f"Resume directory does not exist: {output_dir}")
            sys.exit(1)
        print(f"\n*** RESUMING from {output_dir} ***")
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

    # Report-only mode
    if args.report_only:
        try:
            regenerate_report(output_dir, models, judge_spec)
        except Exception as e:
            import traceback
            print(f"\n!!! FATAL ERROR in regenerate_report: {e}")
            traceback.print_exc()
            sys.exit(1)
        return

    # Run benchmark
    report = run_benchmark(
        models=models,
        output_dir=output_dir,
        judge_spec=judge_spec,
        seed=args.seed,
        dry_run=args.dry_run,
    )

    if report:
        # Also generate analysis tables
        generate_analysis_tables(report, models, output_dir)

    print(f"\n  Done! Results in: {output_dir}")


if __name__ == "__main__":
    main()
