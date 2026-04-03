import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# Global style
# =========================================================

def setup_plot_style():
    sns.set_theme(style="whitegrid")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 11,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


ALGO_LABELS = {
    "bruteforce_opt": "Optimal",
    "greedy_value": "Greedy-Value",
    "greedy_density": "Greedy-Density",
    "greedy_deadline": "Greedy-Deadline",
    "paper_approx": "Paper-Approx",
    "greedy_hybrid_swap": "Hybrid-Swap",
    "greedy_hybrid_ensemble": "Hybrid-Ensemble",
}

ALGO_ORDER_ALL = [
    "bruteforce_opt",
    "greedy_hybrid_ensemble",
    "greedy_hybrid_swap",
    "greedy_density",
    "greedy_value",
    "greedy_deadline",
    "paper_approx",
]

ALGO_ORDER_HEUR = [
    "greedy_hybrid_ensemble",
    "greedy_hybrid_swap",
    "greedy_density",
    "greedy_value",
    "greedy_deadline",
    "paper_approx",
]

# 主文图建议只放关键算法，避免过度拥挤
ALGO_ORDER_MAIN_B = [
    "bruteforce_opt",
    "greedy_hybrid_ensemble",
    "greedy_hybrid_swap",
    "greedy_density",
    "greedy_value",
]

ALGO_ORDER_MAIN_LARGE = [
    "greedy_hybrid_ensemble",
    "greedy_hybrid_swap",
    "greedy_density",
    "greedy_value",
]

ALGO_COLORS = {
    "bruteforce_opt": "#000000",
    "greedy_hybrid_ensemble": "#D62728",
    "greedy_hybrid_swap": "#FF7F0E",
    "greedy_density": "#1F77B4",
    "greedy_value": "#2CA02C",
    "greedy_deadline": "#9467BD",
    "paper_approx": "#8C564B",
}

ALGO_MARKERS = {
    "bruteforce_opt": "o",
    "greedy_hybrid_ensemble": "s",
    "greedy_hybrid_swap": "D",
    "greedy_density": "^",
    "greedy_value": "v",
    "greedy_deadline": "P",
    "paper_approx": "X",
}


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_figure(fig, out_prefix: str):
    ensure_dir(os.path.dirname(out_prefix))
    fig.savefig(out_prefix + ".pdf")
    fig.savefig(out_prefix + ".png")
    fig.savefig(out_prefix + ".svg")
    print(f"Saved figure: {out_prefix}.pdf/.png/.svg")


def plot_line_with_ci(ax, df, x_col, y_col, ci_col, algo_order, xlabel, ylabel, title,
                      xscale=None, yscale=None, ylim=None):
    for algo in algo_order:
        dfa = df[df["algorithm"] == algo].sort_values(x_col)
        if dfa.empty:
            continue

        x = dfa[x_col].tolist()
        y = dfa[y_col].tolist()
        ci = dfa[ci_col].tolist()

        ax.plot(
            x, y,
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )
        ax.fill_between(
            x,
            [yy - cc for yy, cc in zip(y, ci)],
            [yy + cc for yy, cc in zip(y, ci)],
            color=ALGO_COLORS[algo],
            alpha=0.15,
            linewidth=0,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if xscale:
        ax.set_xscale(xscale)
    if yscale:
        ax.set_yscale(yscale)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(True, alpha=0.25)


# =========================================================
# B sweep plots
# =========================================================

def plot_B_main(summary_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(summary_csv)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Left: ratio to optimal
    plot_line_with_ci(
        ax=axes[0],
        df=df[df["algorithm"].isin(ALGO_ORDER_MAIN_B)],
        x_col="B",
        y_col="avg_ratio_to_opt",
        ci_col="ci95_ratio_to_opt",
        algo_order=ALGO_ORDER_MAIN_B,
        xlabel="Decode capacity $B$",
        ylabel="Average ratio to optimal",
        title="(a) Quality vs. decode capacity",
        ylim=(0.0, 1.05),
    )
    axes[0].legend(frameon=True, loc="lower right", ncol=1)

    # Right: exact match rate
    plot_line_with_ci(
        ax=axes[1],
        df=df[df["algorithm"].isin(ALGO_ORDER_MAIN_B)],
        x_col="B",
        y_col="exact_match_rate",
        ci_col="ci95_ratio_to_opt",  # exact match是比例，这里没有单独CI字段，先不用fill更严格；但保留接口
        algo_order=ALGO_ORDER_MAIN_B,
        xlabel="Decode capacity $B$",
        ylabel="Exact-optimal match rate",
        title="(b) Exact-match rate vs. decode capacity",
        ylim=(0.0, 1.05),
    )
    # 去掉右图 fill 的误导，重画为纯线
    axes[1].cla()
    for algo in ALGO_ORDER_MAIN_B:
        dfa = df[df["algorithm"] == algo].sort_values("B")
        if dfa.empty:
            continue
        axes[1].plot(
            dfa["B"], dfa["exact_match_rate"],
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )
    axes[1].set_xlabel("Decode capacity $B$")
    axes[1].set_ylabel("Exact-optimal match rate")
    axes[1].set_title("(b) Exact-match rate vs. decode capacity")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.25)

    save_figure(fig, os.path.join(output_dir, "main_B_sweep"))


def plot_B_appendix(summary_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(summary_csv)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))

    plot_line_with_ci(
        ax=axes[0, 0],
        df=df[df["algorithm"].isin(ALGO_ORDER_ALL)],
        x_col="B",
        y_col="avg_ratio_to_opt",
        ci_col="ci95_ratio_to_opt",
        algo_order=ALGO_ORDER_ALL,
        xlabel="Decode capacity $B$",
        ylabel="Average ratio to optimal",
        title="(a) Ratio to optimal",
        ylim=(0.0, 1.05),
    )

    plot_line_with_ci(
        ax=axes[0, 1],
        df=df[df["algorithm"].isin(ALGO_ORDER_ALL)],
        x_col="B",
        y_col="avg_regret",
        ci_col="ci95_regret",
        algo_order=ALGO_ORDER_ALL,
        xlabel="Decode capacity $B$",
        ylabel="Average regret",
        title="(b) Regret",
        ylim=(0.0, None),
    )

    plot_line_with_ci(
        ax=axes[1, 0],
        df=df[df["algorithm"].isin(ALGO_ORDER_ALL)],
        x_col="B",
        y_col="avg_completed",
        ci_col="ci95_completed",
        algo_order=ALGO_ORDER_ALL,
        xlabel="Decode capacity $B$",
        ylabel="Average completed requests",
        title="(c) Completed requests",
        ylim=(0.0, None),
    )

    plot_line_with_ci(
        ax=axes[1, 1],
        df=df[df["algorithm"].isin(ALGO_ORDER_ALL)],
        x_col="B",
        y_col="avg_runtime_sec",
        ci_col="ci95_runtime_sec",
        algo_order=ALGO_ORDER_ALL,
        xlabel="Decode capacity $B$",
        ylabel="Average runtime (s)",
        title="(d) Runtime",
        yscale="log",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True)
    fig.subplots_adjust(bottom=0.18, wspace=0.28, hspace=0.35)

    save_figure(fig, os.path.join(output_dir, "appendix_B_sweep"))


# =========================================================
# Large-scale n plots
# =========================================================

def plot_large_n_main(summary_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(summary_csv)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Left: total value
    plot_line_with_ci(
        ax=axes[0],
        df=df[df["algorithm"].isin(ALGO_ORDER_MAIN_LARGE)],
        x_col="n",
        y_col="avg_value",
        ci_col="ci95_value",
        algo_order=ALGO_ORDER_MAIN_LARGE,
        xlabel="Number of requests $n$",
        ylabel="Average total value",
        title="(a) Value vs. problem size",
    )
    axes[0].legend(frameon=True, loc="upper left", ncol=1)

    # Right: runtime
    plot_line_with_ci(
        ax=axes[1],
        df=df[df["algorithm"].isin(ALGO_ORDER_MAIN_LARGE)],
        x_col="n",
        y_col="avg_runtime_sec",
        ci_col="ci95_runtime_sec",
        algo_order=ALGO_ORDER_MAIN_LARGE,
        xlabel="Number of requests $n$",
        ylabel="Average runtime (s)",
        title="(b) Runtime vs. problem size",
        yscale="log",
    )

    save_figure(fig, os.path.join(output_dir, "main_large_n"))


def plot_large_n_appendix(summary_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(summary_csv)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))

    plot_line_with_ci(
        ax=axes[0, 0],
        df=df[df["algorithm"].isin(ALGO_ORDER_HEUR)],
        x_col="n",
        y_col="avg_value",
        ci_col="ci95_value",
        algo_order=ALGO_ORDER_HEUR,
        xlabel="Number of requests $n$",
        ylabel="Average total value",
        title="(a) Total value",
    )

    plot_line_with_ci(
        ax=axes[0, 1],
        df=df[df["algorithm"].isin(ALGO_ORDER_HEUR)],
        x_col="n",
        y_col="avg_completed",
        ci_col="ci95_completed",
        algo_order=ALGO_ORDER_HEUR,
        xlabel="Number of requests $n$",
        ylabel="Average completed requests",
        title="(b) Completed requests",
    )

    plot_line_with_ci(
        ax=axes[1, 0],
        df=df[df["algorithm"].isin(ALGO_ORDER_HEUR)],
        x_col="n",
        y_col="avg_relative_to_ensemble",
        ci_col="ci95_relative_to_ensemble",
        algo_order=ALGO_ORDER_HEUR,
        xlabel="Number of requests $n$",
        ylabel="Average value / ensemble value",
        title="(c) Relative to ensemble",
        ylim=(0.0, 1.05),
    )

    plot_line_with_ci(
        ax=axes[1, 1],
        df=df[df["algorithm"].isin(ALGO_ORDER_HEUR)],
        x_col="n",
        y_col="avg_runtime_sec",
        ci_col="ci95_runtime_sec",
        algo_order=ALGO_ORDER_HEUR,
        xlabel="Number of requests $n$",
        ylabel="Average runtime (s)",
        title="(d) Runtime",
        yscale="log",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True)
    fig.subplots_adjust(bottom=0.18, wspace=0.28, hspace=0.35)

    save_figure(fig, os.path.join(output_dir, "appendix_large_n"))


# =========================================================
# Optional boxplots
# =========================================================

def plot_boxplots_B(instance_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(instance_csv)
    df = df[df["algorithm"] != "bruteforce_opt"].copy()

    algo_order = [
        "greedy_hybrid_ensemble",
        "greedy_hybrid_swap",
        "greedy_density",
        "greedy_value",
        "greedy_deadline",
        "paper_approx",
    ]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    sns.boxplot(
        data=df,
        x="B",
        y="ratio_to_opt",
        hue="algorithm",
        hue_order=algo_order,
        palette={a: ALGO_COLORS[a] for a in algo_order},
        linewidth=0.8,
        fliersize=2.0,
        ax=ax,
    )

    ax.set_xlabel("Decode capacity $B$")
    ax.set_ylabel("Per-instance ratio to optimal")
    ax.set_title("Distribution of per-instance quality across $B$")
    ax.set_ylim(0.0, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    labels = [ALGO_LABELS.get(x, x) for x in labels]
    ax.legend(handles, labels, loc="lower right", frameon=True, ncol=2)

    save_figure(fig, os.path.join(output_dir, "boxplot_B_ratio"))


def plot_boxplots_large_n(instance_csv: str, output_dir: str = "figures/pub"):
    df = pd.read_csv(instance_csv)

    algo_order = [
        "greedy_hybrid_ensemble",
        "greedy_hybrid_swap",
        "greedy_density",
        "greedy_value",
        "greedy_deadline",
        "paper_approx",
    ]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    sns.boxplot(
        data=df,
        x="n",
        y="relative_to_ensemble",
        hue="algorithm",
        hue_order=algo_order,
        palette={a: ALGO_COLORS[a] for a in algo_order},
        linewidth=0.8,
        fliersize=2.0,
        ax=ax,
    )

    ax.set_xlabel("Number of requests $n$")
    ax.set_ylabel("Per-instance value / ensemble value")
    ax.set_title("Distribution of heuristic quality relative to ensemble")
    ax.set_ylim(0.0, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    labels = [ALGO_LABELS.get(x, x) for x in labels]
    ax.legend(handles, labels, loc="lower left", frameon=True, ncol=2)

    save_figure(fig, os.path.join(output_dir, "boxplot_large_n_relative"))


# =========================================================
# Main
# =========================================================

def main():
    setup_plot_style()

    results_dir = "results"
    output_dir = "figures/pub"
    ensure_dir(output_dir)

    path_B_summary = os.path.join(results_dir, "sweep_B_with_opt_summary.csv")
    path_B_instances = os.path.join(results_dir, "sweep_B_with_opt_instances.csv")
    path_large_summary = os.path.join(results_dir, "sweep_n_large_heuristics_summary.csv")
    path_large_instances = os.path.join(results_dir, "sweep_n_large_heuristics_instances.csv")

    if os.path.exists(path_B_summary):
        plot_B_main(path_B_summary, output_dir)
        plot_B_appendix(path_B_summary, output_dir)

    if os.path.exists(path_large_summary):
        plot_large_n_main(path_large_summary, output_dir)
        plot_large_n_appendix(path_large_summary, output_dir)

    if os.path.exists(path_B_instances):
        plot_boxplots_B(path_B_instances, output_dir)

    if os.path.exists(path_large_instances):
        plot_boxplots_large_n(path_large_instances, output_dir)


if __name__ == "__main__":
    main()