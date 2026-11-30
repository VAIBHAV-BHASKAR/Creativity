"""Generate EMNLP tables and analysis from existing pilot_report.json.

Usage:
    python scripts/generate_emnlp_outputs.py [--report-path PATH]
"""
import json
import sys
from pathlib import Path

# ── Model metadata ────────────────────────────────────────────────────
MODEL_INFO = {
    "groq/llama-3.1-8b-instant": ("LLaMA-3.1-8B", "LLaMA", "8B"),
    "groq/llama-3.3-70b-versatile": ("LLaMA-3.3-70B", "LLaMA", "70B"),
    "groq/meta-llama/llama-4-scout-17b-16e-instruct": ("LLaMA-4-Scout", "LLaMA", "17B"),
    "groq/meta-llama/llama-4-maverick-17b-128e-instruct": ("LLaMA-4-Maverick", "LLaMA", "109B MoE"),
    "groq/qwen/qwen3-32b": ("Qwen3-32B", "Qwen", "32B"),
    "groq/openai/gpt-oss-120b": ("GPT-OSS-120B", "GPT", "120B"),
    "groq/moonshotai/kimi-k2-instruct": ("Kimi-K2", "Kimi", "~1T MoE"),
}


def load_report(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Main EMNLP table ─────────────────────────────────────────────────
def generate_main_table(report: dict, output_path: Path) -> None:
    summary = report.get("summary", {})
    if not summary:
        print("  No summary data!")
        return

    t3_summary = report.get("task3", {}).get("summary", {})
    has_judge = any(
        "judge_composite" in t3_summary.get(mk, {})
        for mk in summary.keys()
    )

    # Find best scores for bolding
    cols = [
        "task1_f1",
        "task2_structural_mapping",
        "task2_gold_alignment",
        "task3_pass_rate",
        "task3_specificity",
    ]
    if has_judge:
        cols.append("task3_judge_composite")

    best = {}
    for col in cols:
        scores = [summary[mk].get(col, 0.0) for mk in summary]
        if scores:
            best[col] = max(scores)

    n_cols = 8 + (1 if has_judge else 0)
    col_spec = "l" * 3 + "r" * (n_cols - 3)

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

    header = [
        r"\textbf{Model}", r"\textbf{Family}", r"\textbf{Size}",
        r"\textbf{T1-F1}", r"\textbf{T2-Map}", r"\textbf{T2-Align}",
        r"\textbf{T3-Pass}", r"\textbf{T3-Spec}",
    ]
    if has_judge:
        header.append(r"\textbf{Judge}")
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    # Sort by family then size
    def sort_key(mk):
        info = MODEL_INFO.get(mk, (mk, "?", "?"))
        return (info[1], info[2], mk)

    sorted_keys = sorted(summary.keys(), key=sort_key)
    prev_family = None

    for mk in sorted_keys:
        s = summary[mk]
        info = MODEL_INFO.get(mk, (mk.split("/")[-1], "?", "?"))
        dname, fam, sz = info

        if prev_family and fam != prev_family:
            lines.append(r"\midrule")
        prev_family = fam

        def _fmt(val, col_name, decimals=3):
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

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    latex = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex)
    print(f"  Main table → {output_path}")


# ── Condition effect table ────────────────────────────────────────────
def generate_condition_table(report: dict, output_path: Path) -> None:
    t1_sum = report.get("task1", {}).get("summary", {})
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Effect of prompting condition on Task 1 (Problem Discovery) F1.}",
        r"\label{tab:condition-effect}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"\textbf{Model} & \textbf{Zero-shot} & \textbf{Instructed} & \textbf{Few-shot} \\",
        r"\midrule",
    ]
    for mk in sorted(t1_sum.keys()):
        dname = MODEL_INFO.get(mk, (mk,))[0]
        bc = t1_sum[mk].get("by_condition", {})
        zs = bc.get("zero_shot", {}).get("f1", 0)
        inst = bc.get("instructed", {}).get("f1", 0)
        fs = bc.get("few_shot", {}).get("f1", 0)
        lines.append(f"{dname} & {zs:.3f} & {inst:.3f} & {fs:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Condition table → {output_path}")


# ── Difficulty gradient table ─────────────────────────────────────────
def generate_difficulty_table(report: dict, output_path: Path) -> None:
    t1_sum = report.get("task1", {}).get("summary", {})
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Task 1 recall by problem difficulty level.}",
        r"\label{tab:difficulty-gradient}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"\textbf{Model} & \textbf{Obvious} & \textbf{Moderate} & \textbf{Subtle} \\",
        r"\midrule",
    ]
    for mk in sorted(t1_sum.keys()):
        dname = MODEL_INFO.get(mk, (mk,))[0]
        bd = t1_sum[mk].get("by_difficulty", {})
        ob = bd.get("obvious", 0)
        mod = bd.get("moderate", 0)
        sub = bd.get("subtle", 0)
        lines.append(f"{dname} & {ob:.3f} & {mod:.3f} & {sub:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Difficulty table → {output_path}")


# ── Distance effect table ─────────────────────────────────────────────
def generate_distance_table(report: dict, output_path: Path) -> None:
    t2_sum = report.get("task2", {}).get("summary", {})
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Task 2 gold alignment by analogical distance band.}",
        r"\label{tab:distance-effect}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"\textbf{Model} & \textbf{Near} & \textbf{Medium} & \textbf{Far} \\",
        r"\midrule",
    ]
    for mk in sorted(t2_sum.keys()):
        dname = MODEL_INFO.get(mk, (mk,))[0]
        bd = t2_sum[mk].get("by_distance", {})
        near = bd.get("near", 0)
        med = bd.get("medium", 0)
        far = bd.get("far", 0)
        lines.append(f"{dname} & {near:.3f} & {med:.3f} & {far:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Distance table → {output_path}")


# ── Plain-text summary ───────────────────────────────────────────────
def print_summary(report: dict) -> None:
    summary = report.get("summary", {})
    print("\n" + "=" * 100)
    print("CREATIVETRANSFERBENCH — 7-MODEL COMPARISON")
    print("=" * 100)

    hdr = f"{'Model':<24s} {'Family':<8s} {'Size':<10s} {'T1-F1':>7s} {'T2-Map':>7s} {'T2-Aln':>7s} {'T3-Pas':>7s} {'T3-Spc':>7s}"
    print(f"\n{hdr}")
    print("-" * len(hdr))

    sorted_keys = sorted(summary.keys(), key=lambda mk: MODEL_INFO.get(mk, ("", "", ""))[1])
    for mk in sorted_keys:
        s = summary[mk]
        info = MODEL_INFO.get(mk, (mk.split("/")[-1], "?", "?"))
        dname, fam, sz = info
        print(
            f"{dname:<24s} {fam:<8s} {sz:<10s} "
            f"{s.get('task1_f1', 0):>7.3f} "
            f"{s.get('task2_structural_mapping', 0):>7.3f} "
            f"{s.get('task2_gold_alignment', 0):>7.3f} "
            f"{s.get('task3_pass_rate', 0):>7.3f} "
            f"{s.get('task3_specificity', 0):>7.3f}"
        )

    # Condition effect
    t1_sum = report.get("task1", {}).get("summary", {})
    if t1_sum:
        print(f"\n{'--- Condition Effect (Task 1 F1) ---':^80s}")
        print(f"{'Model':<24s} {'Zero-shot':>10s} {'Instructed':>10s} {'Few-shot':>10s}")
        print("-" * 54)
        for mk in sorted_keys:
            bc = t1_sum.get(mk, {}).get("by_condition", {})
            dname = MODEL_INFO.get(mk, (mk,))[0]
            zs = bc.get("zero_shot", {}).get("f1", 0)
            inst = bc.get("instructed", {}).get("f1", 0)
            fs = bc.get("few_shot", {}).get("f1", 0)
            print(f"{dname:<24s} {zs:>10.3f} {inst:>10.3f} {fs:>10.3f}")

    # Difficulty gradient
    if t1_sum:
        print(f"\n{'--- Difficulty Gradient (Task 1 Recall) ---':^80s}")
        print(f"{'Model':<24s} {'Obvious':>10s} {'Moderate':>10s} {'Subtle':>10s}")
        print("-" * 54)
        for mk in sorted_keys:
            bd = t1_sum.get(mk, {}).get("by_difficulty", {})
            dname = MODEL_INFO.get(mk, (mk,))[0]
            print(
                f"{dname:<24s} "
                f"{bd.get('obvious', 0):>10.3f} "
                f"{bd.get('moderate', 0):>10.3f} "
                f"{bd.get('subtle', 0):>10.3f}"
            )

    # Distance effect
    t2_sum = report.get("task2", {}).get("summary", {})
    if t2_sum:
        print(f"\n{'--- Distance Effect (Task 2 Gold Alignment) ---':^80s}")
        print(f"{'Model':<24s} {'Near':>10s} {'Medium':>10s} {'Far':>10s}")
        print("-" * 54)
        for mk in sorted_keys:
            bd = t2_sum.get(mk, {}).get("by_distance", {})
            dname = MODEL_INFO.get(mk, (mk,))[0]
            print(
                f"{dname:<24s} "
                f"{bd.get('near', 0):>10.3f} "
                f"{bd.get('medium', 0):>10.3f} "
                f"{bd.get('far', 0):>10.3f}"
            )

    print("\n" + "=" * 100)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate EMNLP outputs from pilot_report.json")
    parser.add_argument("--report-path", type=str,
                        default="pilot_outputs/20260213_193029/pilot_report.json")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    if not report_path.exists():
        print(f"Report not found: {report_path}")
        sys.exit(1)

    print(f"\nLoading report from: {report_path}")
    report = load_report(report_path)

    output_dir = report_path.parent

    # Generate all tables
    generate_main_table(report, output_dir / "emnlp_table.tex")
    generate_condition_table(report, output_dir / "condition_effect_table.tex")
    generate_difficulty_table(report, output_dir / "difficulty_gradient_table.tex")
    generate_distance_table(report, output_dir / "distance_effect_table.tex")

    # Print summary
    print_summary(report)

    print(f"\n  All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
