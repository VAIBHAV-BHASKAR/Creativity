"""Publication-quality visualization suite for CreativeTransferBench.

Generates all figures needed for the benchmark paper:
- Figure 1: Headline comparison (grouped bar chart across all tasks)
- Figure 2: Prompting condition effect (paired bar/line by task)
- Figure 3: Analogical distance vs. performance (scatter + regression)
- Figure 4: Task 3 dimension radar chart (per-model)
- Figure 5: Cross-task heatmap (model x task x condition)
- Figure 6: Difficulty gradient analysis (Task 1)
- Figure 7: Distance band analysis (Task 2: near vs. medium vs. far)
- Figure 8: Inter-rater reliability visualization
- Figure 9: Critical difference diagram (Nemenyi post-hoc)
- Figure 10: Effect size forest plot (Cliff's delta)

All figures use a consistent publication style (serif fonts, 300 DPI,
appropriate for NeurIPS/ACL/EMNLP camera-ready).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Publication style configuration
# ---------------------------------------------------------------------------

# Color palette — colorblind-safe, print-friendly (based on Okabe-Ito)
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "cyan": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}

MODEL_COLORS = [
    COLORS["blue"],
    COLORS["orange"],
    COLORS["green"],
    COLORS["red"],
    COLORS["purple"],
    COLORS["cyan"],
]

CONDITION_COLORS = {
    "zero_shot": COLORS["blue"],
    "instructed": COLORS["orange"],
    "few_shot": COLORS["green"],
}

CONDITION_LABELS = {
    "zero_shot": "Zero-shot",
    "instructed": "Instructed",
    "few_shot": "Few-shot",
}

DISTANCE_COLORS = {
    "near": COLORS["green"],
    "medium": COLORS["orange"],
    "far": COLORS["red"],
}


def _apply_pub_style() -> None:
    """Apply publication-quality matplotlib style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.framealpha": 0.9,
        "figure.figsize": (7, 4.5),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


_apply_pub_style()


def _save(fig: plt.Figure, path: Path | None) -> None:
    """Save figure if path is provided, for both PNG and PDF."""
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        # Also save PDF for LaTeX inclusion
        pdf_path = path.with_suffix(".pdf")
        fig.savefig(pdf_path)


# ---------------------------------------------------------------------------
# Figure 1: Headline comparison — grouped bars across all 3 tasks
# ---------------------------------------------------------------------------

def plot_headline_comparison(
    task1_scores: dict[str, float],
    task2_scores: dict[str, float],
    task3_scores: dict[str, float],
    output_path: Path | None = None,
) -> plt.Figure:
    """Grouped bar chart showing each model's aggregate score on all 3 tasks.

    Args:
        task1_scores: model_name -> F1 score (0-1)
        task2_scores: model_name -> composite score (0-1)
        task3_scores: model_name -> composite score (1-5, will be normalized)
        output_path: Optional path to save.
    """
    models = list(task1_scores.keys())
    n = len(models)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(7, n * 1.5), 5))

    t1 = [task1_scores.get(m, 0) for m in models]
    t2 = [task2_scores.get(m, 0) for m in models]
    # Normalize Task 3 from 1-5 to 0-1 scale for visual comparison
    t3 = [(task3_scores.get(m, 1) - 1) / 4 for m in models]

    bars1 = ax.bar(x - width, t1, width, label="Task 1: Problem Discovery (F1)",
                   color=COLORS["blue"], edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x, t2, width, label="Task 2: Analogical Mapping",
                   color=COLORS["orange"], edgecolor="white", linewidth=0.5)
    bars3 = ax.bar(x + width, t3, width, label="Task 3: Generative Synthesis",
                   color=COLORS["green"], edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model")
    ax.set_ylabel("Normalized Score (0-1)")
    ax.set_title("CreativeTransferBench: Headline Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Prompting condition effect
# ---------------------------------------------------------------------------

def plot_condition_effect(
    results: dict[str, dict[str, float]],
    task_name: str = "Task 1",
    metric_name: str = "F1",
    output_path: Path | None = None,
) -> plt.Figure:
    """Grouped bar chart showing prompting condition effect per model.

    Args:
        results: model_name -> {condition -> score}
        task_name: Label for the task.
        metric_name: Label for the y-axis metric.
        output_path: Optional path to save.
    """
    models = list(results.keys())
    conditions = ["zero_shot", "instructed", "few_shot"]
    n = len(models)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(7, n * 1.8), 5))

    for i, cond in enumerate(conditions):
        values = [results[m].get(cond, 0) for m in models]
        ax.bar(x + i * width, values, width,
               label=CONDITION_LABELS[cond],
               color=CONDITION_COLORS[cond],
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Model")
    ax.set_ylabel(metric_name)
    ax.set_title(f"{task_name}: {metric_name} by Prompting Condition")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.legend()

    # Add Gick & Holyoak reference lines if applicable
    if metric_name in ("F1", "Recall"):
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Analogical distance vs. performance (scatter + regression)
# ---------------------------------------------------------------------------

def plot_distance_vs_performance(
    data: list[dict[str, Any]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Scatter plot with regression: analogical distance vs. performance.

    Each point is one (model, problem, gold_analogy) triple.

    Args:
        data: List of dicts with keys: model, distance (float 0-1),
              score (float), distance_label ("near"/"medium"/"far").
        output_path: Optional path to save.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    # Separate by distance band for coloring
    for label, color in DISTANCE_COLORS.items():
        pts = [d for d in data if d.get("distance_label") == label]
        if pts:
            xs = [p["distance"] for p in pts]
            ys = [p["score"] for p in pts]
            ax.scatter(xs, ys, c=color, label=label.capitalize(),
                       alpha=0.7, edgecolors="black", linewidths=0.5, s=60, zorder=3)

    # Overall regression line
    all_x = np.array([d["distance"] for d in data])
    all_y = np.array([d["score"] for d in data])
    if len(all_x) >= 3:
        z = np.polyfit(all_x, all_y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 100)
        ax.plot(x_line, p(x_line), "--", color=COLORS["black"], alpha=0.5,
                linewidth=1.5, label=f"Trend (slope={z[0]:.2f})", zorder=2)

    # Add Spearman rho annotation
    if len(all_x) >= 3:
        from scipy import stats
        rho, pval = stats.spearmanr(all_x, all_y)
        ax.annotate(
            f"Spearman $\\rho$ = {rho:.2f}\n$p$ = {pval:.3f}",
            xy=(0.02, 0.02), xycoords="axes fraction",
            fontsize=10, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
        )

    ax.set_xlabel("Analogical Distance")
    ax.set_ylabel("Structural Mapping Quality")
    ax.set_title("Task 2: Does Performance Degrade with Analogical Distance?")
    ax.set_xlim(-0.05, 1.05)
    ax.legend(loc="upper right")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Task 3 radar chart
# ---------------------------------------------------------------------------

def plot_task3_radar(
    dimension_scores: dict[str, dict[str, float]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Radar chart comparing models across Task 3 evaluation dimensions.

    Args:
        dimension_scores: model_name -> {dimension -> score (1-5)}.
        output_path: Optional path to save.
    """
    dimensions = ["structural_leverage", "specificity", "novelty", "feasibility"]
    dim_labels = ["Structural\nLeverage", "Specificity", "Novelty", "Feasibility"]
    n_dims = len(dimensions)

    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"projection": "polar"})

    for i, (model_name, scores) in enumerate(dimension_scores.items()):
        values = [scores.get(d, 0) for d in dimensions]
        values += values[:1]
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        ax.plot(angles, values, "-o", linewidth=2, label=model_name,
                color=color, markersize=7, zorder=3)
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=11)
    ax.set_ylim(0, 5.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=9)
    ax.set_title("Task 3: Generative Synthesis Quality Profile", y=1.08,
                 fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.05))

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Cross-task heatmap
# ---------------------------------------------------------------------------

def plot_cross_task_heatmap(
    scores: dict[str, dict[str, dict[str, float]]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Heatmap: models (rows) x task-condition (columns).

    Args:
        scores: model -> {task_condition -> score},
                e.g. {"GPT-4o": {"T1_zero": 0.45, "T1_inst": 0.62, ...}}
        output_path: Optional path to save.
    """
    models = list(scores.keys())
    all_cols = sorted(
        set(col for model_data in scores.values() for col in model_data)
    )

    matrix = np.zeros((len(models), len(all_cols)))
    for i, model in enumerate(models):
        for j, col in enumerate(all_cols):
            matrix[i, j] = scores[model].get(col, 0)

    fig, ax = plt.subplots(figsize=(max(8, len(all_cols) * 0.9), max(4, len(models) * 0.8)))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(all_cols)))
    col_labels = [c.replace("_", "\n") for c in all_cols]
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)

    # Cell annotations
    for i in range(len(models)):
        for j in range(len(all_cols)):
            val = matrix[i, j]
            text_color = "white" if val < 0.35 or val > 0.75 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=text_color, fontweight="bold")

    ax.set_title("Performance Across Tasks and Conditions", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Score (normalized 0-1)")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Difficulty gradient (Task 1)
# ---------------------------------------------------------------------------

def plot_difficulty_gradient(
    results: dict[str, dict[str, float]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Bar chart: model performance by problem difficulty level.

    Args:
        results: model_name -> {"obvious": recall, "moderate": recall, "subtle": recall}
        output_path: Optional path to save.
    """
    models = list(results.keys())
    difficulties = ["obvious", "moderate", "subtle"]
    diff_colors = [COLORS["green"], COLORS["orange"], COLORS["red"]]
    n = len(models)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(7, n * 1.5), 5))

    for i, (diff, color) in enumerate(zip(difficulties, diff_colors)):
        values = [results[m].get(diff, 0) for m in models]
        ax.bar(x + i * width, values, width, label=diff.capitalize(),
               color=color, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Model")
    ax.set_ylabel("Recall")
    ax.set_title("Task 1: Problem Discovery by Difficulty Level")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend(title="Difficulty")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 7: Distance band analysis (Task 2)
# ---------------------------------------------------------------------------

def plot_distance_band_analysis(
    results: dict[str, dict[str, float]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Grouped bar chart: model performance by analogical distance band.

    Args:
        results: model_name -> {"near": score, "medium": score, "far": score}
        output_path: Optional path to save.
    """
    models = list(results.keys())
    bands = ["near", "medium", "far"]
    n = len(models)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(7, n * 1.5), 5))

    for i, band in enumerate(bands):
        values = [results[m].get(band, 0) for m in models]
        ax.bar(x + i * width, values, width, label=band.capitalize(),
               color=DISTANCE_COLORS[band], edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Model")
    ax.set_ylabel("Structural Mapping Quality")
    ax.set_title("Task 2: Performance Across Analogical Distance Bands")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend(title="Distance")

    # Add annotation about expected pattern
    ax.annotate(
        "Dunbar (1997): Only 2/99\nlab analogies were far-transfer",
        xy=(0.98, 0.98), xycoords="axes fraction",
        fontsize=8, ha="right", va="top", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 8: Inter-rater reliability
# ---------------------------------------------------------------------------

def plot_interrater_reliability(
    alpha_values: dict[str, float],
    output_path: Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart of Krippendorff's alpha per dimension.

    Args:
        alpha_values: dimension_name -> alpha value.
        output_path: Optional path to save.
    """
    dims = list(alpha_values.keys())
    vals = [alpha_values[d] for d in dims]
    dim_labels = [d.replace("_", " ").title() for d in dims]

    fig, ax = plt.subplots(figsize=(7, max(3, len(dims) * 0.7)))

    colors = [COLORS["green"] if v >= 0.67 else
              COLORS["orange"] if v >= 0.33 else COLORS["red"]
              for v in vals]

    bars = ax.barh(dim_labels, vals, color=colors, edgecolor="white", linewidth=0.5)

    # Threshold lines
    ax.axvline(x=0.67, color=COLORS["black"], linestyle="--", alpha=0.5, linewidth=1)
    ax.axvline(x=0.80, color=COLORS["black"], linestyle=":", alpha=0.5, linewidth=1)
    ax.text(0.67, len(dims) - 0.3, "acceptable", fontsize=8, ha="left", va="bottom")
    ax.text(0.80, len(dims) - 0.3, "good", fontsize=8, ha="left", va="bottom")

    # Value labels
    for bar, val in zip(bars, vals):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", ha="left", va="center", fontsize=10)

    ax.set_xlabel("Krippendorff's Alpha")
    ax.set_title("Inter-Rater Reliability by Evaluation Dimension")
    ax.set_xlim(0, 1.05)

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 9: Critical difference diagram (Nemenyi)
# ---------------------------------------------------------------------------

def plot_critical_difference_diagram(
    average_ranks: dict[str, float],
    critical_difference: float,
    output_path: Path | None = None,
) -> plt.Figure:
    """Critical difference diagram for Nemenyi post-hoc test.

    Models whose rank difference is less than CD are connected by a thick
    line, indicating no significant difference.

    Args:
        average_ranks: model_name -> average rank.
        critical_difference: The CD value from Nemenyi test.
        output_path: Optional path to save.
    """
    sorted_models = sorted(average_ranks.items(), key=lambda x: x[1])
    n = len(sorted_models)

    fig, ax = plt.subplots(figsize=(max(8, n * 1.2), 3))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.5, 1.5)

    # Draw the rank axis
    ax.hlines(1, 0.5, n + 0.5, color="black", linewidth=0.5)
    for rank in range(1, n + 1):
        ax.vlines(rank, 0.95, 1.05, color="black", linewidth=0.5)
        ax.text(rank, 1.1, str(rank), ha="center", va="bottom", fontsize=9)

    # Place models at their average rank
    for i, (model, rank) in enumerate(sorted_models):
        y_offset = 0.3 if i % 2 == 0 else 0.6
        ax.plot(rank, 1, "o", color=MODEL_COLORS[i % len(MODEL_COLORS)],
                markersize=10, zorder=5)
        ax.annotate(
            f"{model}\n({rank:.2f})",
            xy=(rank, 1), xytext=(rank, 1 - y_offset),
            ha="center", va="top", fontsize=9,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
        )

    # Draw CD bar
    ax.annotate("", xy=(1, 1.35), xytext=(1 + critical_difference, 1.35),
                arrowprops=dict(arrowstyle="<->", color=COLORS["red"], lw=2))
    ax.text(1 + critical_difference / 2, 1.4, f"CD = {critical_difference:.2f}",
            ha="center", va="bottom", fontsize=9, color=COLORS["red"])

    # Connect non-significant pairs with thick lines
    for i, (m1, r1) in enumerate(sorted_models):
        for j, (m2, r2) in enumerate(sorted_models):
            if j > i and abs(r1 - r2) < critical_difference:
                y_bar = 0.85 - (i * 0.05)
                ax.hlines(y_bar, r1, r2, color=COLORS["blue"],
                          linewidth=3, alpha=0.4)

    ax.set_title("Critical Difference Diagram (Nemenyi Post-Hoc)",
                 fontweight="bold")
    ax.axis("off")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 10: Effect size forest plot
# ---------------------------------------------------------------------------

def plot_effect_size_forest(
    comparisons: list[dict[str, Any]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Forest plot of Cliff's delta effect sizes for pairwise comparisons.

    Args:
        comparisons: List of dicts with keys: label (str), delta (float),
                     magnitude (str).
        output_path: Optional path to save.
    """
    n = len(comparisons)
    fig, ax = plt.subplots(figsize=(8, max(3, n * 0.5)))

    labels = [c["label"] for c in comparisons]
    deltas = [c["delta"] for c in comparisons]
    magnitudes = [c["magnitude"] for c in comparisons]

    y_pos = np.arange(n)

    mag_colors = {
        "negligible": COLORS["cyan"],
        "small": COLORS["green"],
        "medium": COLORS["orange"],
        "large": COLORS["red"],
    }
    colors = [mag_colors.get(m, COLORS["black"]) for m in magnitudes]

    ax.barh(y_pos, deltas, color=colors, edgecolor="white", linewidth=0.5, height=0.6)
    ax.axvline(x=0, color="black", linewidth=0.8)

    # Threshold zones
    for threshold, label in [(-0.474, ""), (-0.33, ""), (-0.147, ""),
                              (0.147, ""), (0.33, ""), (0.474, "")]:
        ax.axvline(x=threshold, color="gray", linewidth=0.5,
                   linestyle=":", alpha=0.4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Cliff's Delta (effect size)")
    ax.set_title("Pairwise Effect Sizes", fontweight="bold")
    ax.set_xlim(-1.1, 1.1)

    # Legend for magnitude
    legend_handles = [
        mpatches.Patch(color=mag_colors[m], label=m.capitalize())
        for m in ["negligible", "small", "medium", "large"]
    ]
    ax.legend(handles=legend_handles, loc="lower right", title="Magnitude")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 11: Gick-Holyoak replication analysis
# ---------------------------------------------------------------------------

def plot_gick_holyoak_comparison(
    model_rates: dict[str, dict[str, float]],
    output_path: Path | None = None,
) -> plt.Figure:
    """Compare model performance across prompting conditions with
    Gick & Holyoak's (1980, 1983) human baseline transfer rates.

    Args:
        model_rates: model_name -> {"zero_shot": rate, "instructed": rate, "few_shot": rate}
        output_path: Optional path to save.
    """
    human_rates = {
        "zero_shot": 0.10,
        "instructed": 0.30,
        "few_shot": 0.77,
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    conditions = ["zero_shot", "instructed", "few_shot"]
    x_positions = np.arange(len(conditions))

    # Human baseline
    human_vals = [human_rates[c] for c in conditions]
    ax.plot(x_positions, human_vals, "s--", color=COLORS["black"],
            markersize=10, linewidth=2, label="Human baseline (G&H 1980/83)",
            zorder=4)

    # Model lines
    for i, (model, rates) in enumerate(model_rates.items()):
        vals = [rates.get(c, 0) for c in conditions]
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        ax.plot(x_positions, vals, "o-", color=color, markersize=8,
                linewidth=2, label=model, zorder=3)

    ax.set_xticks(x_positions)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions])
    ax.set_ylabel("Transfer / Discovery Rate")
    ax.set_title("Prompting Condition Effect:\nLLMs vs. Human Analogical Transfer Rates",
                 fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")

    # Annotate the conditions
    ax.annotate("No hint", xy=(0, 0.10), xytext=(0.15, 0.05),
                fontsize=8, fontstyle="italic", color="gray")
    ax.annotate("Explicit hint", xy=(1, 0.30), xytext=(1.15, 0.25),
                fontsize=8, fontstyle="italic", color="gray")
    ax.annotate("Schema induction", xy=(2, 0.77), xytext=(1.6, 0.82),
                fontsize=8, fontstyle="italic", color="gray")

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ---------------------------------------------------------------------------
# Figure 12: Domain heatmap (Task 1 recall by domain)
# ---------------------------------------------------------------------------

def plot_domain_heatmap(
    results: dict[str, dict[str, float]],
    task_name: str = "Task 1",
    metric_name: str = "F1",
    output_path: Path | None = None,
) -> plt.Figure:
    """Heatmap of model performance by domain.

    Args:
        results: model_name -> {domain -> score}
        task_name: Task label.
        metric_name: Metric label.
        output_path: Optional path to save.
    """
    models = list(results.keys())
    domains = sorted(set(d for m_data in results.values() for d in m_data))
    domain_labels = [d.replace("_", " ").title() for d in domains]

    matrix = np.zeros((len(models), len(domains)))
    for i, model in enumerate(models):
        for j, domain in enumerate(domains):
            matrix[i, j] = results[model].get(domain, 0)

    fig, ax = plt.subplots(figsize=(max(8, len(domains) * 1.2),
                                     max(3, len(models) * 0.7)))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels(domain_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)

    for i in range(len(models)):
        for j in range(len(domains)):
            val = matrix[i, j]
            text_color = "white" if val < 0.35 or val > 0.75 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

    ax.set_title(f"{task_name}: {metric_name} by Domain", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(metric_name)

    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ===========================================================================
# End-to-end pipeline: generate all figures from a benchmark run
# ===========================================================================

def generate_all_figures(
    benchmark_results: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Generate all publication figures from a benchmark run result.

    This is the main entry point for generating the complete figure set.

    Args:
        benchmark_results: The full results dict from BenchmarkRunner.run().
            Each model key maps to a dict with task1, task2, task3 result lists.
        output_dir: Directory to write figures to.

    Returns:
        List of paths to generated figure files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    models = list(benchmark_results.keys())

    # --- Aggregate scores for headline comparison ---
    task1_f1 = {}
    task1_by_condition: dict[str, dict[str, float]] = {}
    task2_by_condition: dict[str, dict[str, float]] = {}

    for model_key, model_data in benchmark_results.items():
        # Task 1
        t1_results = model_data.get("task1", [])
        if t1_results:
            task1_f1[model_key] = np.mean([r["f1"] for r in t1_results])
            task1_by_condition[model_key] = {}
            for cond in ["zero_shot", "instructed", "few_shot"]:
                cond_results = [r for r in t1_results if r["condition"] == cond]
                if cond_results:
                    task1_by_condition[model_key][cond] = np.mean(
                        [r["f1"] for r in cond_results]
                    )

        # Task 2
        t2_results = model_data.get("task2", [])
        if t2_results:
            task2_by_condition[model_key] = {}
            for cond in ["zero_shot", "instructed", "few_shot"]:
                cond_results = [r for r in t2_results if r["condition"] == cond]
                if cond_results:
                    task2_by_condition[model_key][cond] = np.mean(
                        [r.get("structural_mapping_score", 0) for r in cond_results]
                    )

    # --- Figure 2: Condition effect (Task 1) ---
    if task1_by_condition:
        path = output_dir / "fig2_condition_effect_task1.png"
        plot_condition_effect(task1_by_condition, "Task 1: Problem Discovery", "F1", path)
        generated.append(path)

    # --- Figure 2b: Condition effect (Task 2) ---
    if task2_by_condition:
        path = output_dir / "fig2b_condition_effect_task2.png"
        plot_condition_effect(task2_by_condition, "Task 2: Analogical Mapping",
                              "Structural Mapping Score", path)
        generated.append(path)

    # --- Figure 3: Distance vs. performance ---
    distance_data: list[dict] = []
    for model_key, model_data in benchmark_results.items():
        for r in model_data.get("task2", []):
            if r.get("best_match_distance") and r.get("gold_alignment_score"):
                dist_val = {"near": 0.2, "medium": 0.5, "far": 0.85}.get(
                    r["best_match_distance"], 0.5
                )
                distance_data.append({
                    "model": model_key,
                    "distance": dist_val,
                    "score": r["gold_alignment_score"],
                    "distance_label": r["best_match_distance"],
                })

    if len(distance_data) >= 3:
        path = output_dir / "fig3_distance_vs_performance.png"
        plot_distance_vs_performance(distance_data, path)
        generated.append(path)

    # --- Figure 11: Gick-Holyoak comparison ---
    if task1_by_condition:
        path = output_dir / "fig11_gick_holyoak_comparison.png"
        plot_gick_holyoak_comparison(task1_by_condition, path)
        generated.append(path)

    print(f"Generated {len(generated)} figures in {output_dir}")
    return generated
