import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================
# Global plot style
# =========================

def setup_plot_style():
    sns.set_theme(style="whitegrid")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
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

ALGO_ORDER = [
    "bruteforce_opt",
    "greedy_hybrid_ensemble",
    "greedy_hybrid_swap",
    "greedy_density",
    "greedy_value",
    "greedy_deadline",
    "paper_approx",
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


def map_algo_label(series):
    return series.map(lambda x: ALGO_LABELS.get(x, x))


# =========================
# Figure 1: sweep n
# =========================

def plot_sweep_n_ratio(summary_csv: str, output_dir: str = "figures"):
    df = pd.read_csv(summary_csv)
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()
    df["algorithm_label"] = map_algo_label(df["algorithm"])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    for algo in ALGO_ORDER:
        dfa = df[df["algorithm"] == algo].sort_values("n")
        if dfa.empty:
            continue

        ax.plot(
            dfa["n"],
            dfa["avg_ratio_to_opt"],
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )

    ax.set_xlabel("Number of requests $n$")
    ax.set_ylabel("Average ratio to optimal")
    ax.set_title("Solution quality vs. problem size")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(sorted(df["n"].unique()))
    ax.legend(frameon=True, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3)

    save_figure(fig, os.path.join(output_dir, "sweep_n_ratio"))
    plt.close(fig)


def plot_sweep_n_runtime(summary_csv: str, output_dir: str = "figures"):
    df = pd.read_csv(summary_csv)
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    for algo in ALGO_ORDER:
        dfa = df[df["algorithm"] == algo].sort_values("n")
        if dfa.empty:
            continue

        ax.plot(
            dfa["n"],
            dfa["avg_runtime_sec"],
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )

    ax.set_xlabel("Number of requests $n$")
    ax.set_ylabel("Average runtime (s)")
    ax.set_title("Runtime vs. problem size")
    ax.set_yscale("log")
    ax.set_xticks(sorted(df["n"].unique()))
    ax.legend(frameon=True, loc="upper left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    save_figure(fig, os.path.join(output_dir, "sweep_n_runtime"))
    plt.close(fig)


# =========================
# Figure 2: slack sweep
# =========================

def plot_sweep_slack_ratio(summary_csv: str, output_dir: str = "figures"):
    df = pd.read_csv(summary_csv)
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()

    slack_order = ["tight", "medium", "loose"]
    df["slack_name"] = pd.Categorical(df["slack_name"], categories=slack_order, ordered=True)
    df = df.sort_values(["slack_name"])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    x_map = {name: i for i, name in enumerate(slack_order)}

    for algo in ALGO_ORDER:
        dfa = df[df["algorithm"] == algo].sort_values("slack_name")
        if dfa.empty:
            continue

        xs = [x_map[s] for s in dfa["slack_name"]]
        ys = dfa["avg_ratio_to_opt"].tolist()

        ax.plot(
            xs,
            ys,
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )

    ax.set_xlabel("Slack regime")
    ax.set_ylabel("Average ratio to optimal")
    ax.set_title("Solution quality vs. deadline slack")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(x_map.values()))
    ax.set_xticklabels(slack_order)
    ax.legend(frameon=True, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3)

    save_figure(fig, os.path.join(output_dir, "sweep_slack_ratio"))
    plt.close(fig)


def plot_sweep_slack_completed(summary_csv: str, output_dir: str = "figures"):
    df = pd.read_csv(summary_csv)
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()

    slack_order = ["tight", "medium", "loose"]
    df["slack_name"] = pd.Categorical(df["slack_name"], categories=slack_order, ordered=True)
    df = df.sort_values(["slack_name"])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    x_map = {name: i for i, name in enumerate(slack_order)}

    for algo in ALGO_ORDER:
        dfa = df[df["algorithm"] == algo].sort_values("slack_name")
        if dfa.empty:
            continue

        xs = [x_map[s] for s in dfa["slack_name"]]
        ys = dfa["avg_completed"].tolist()

        ax.plot(
            xs,
            ys,
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
        )

    ax.set_xlabel("Slack regime")
    ax.set_ylabel("Average number of completed requests")
    ax.set_title("Completed requests vs. deadline slack")
    ax.set_xticks(list(x_map.values()))
    ax.set_xticklabels(slack_order)
    ax.legend(frameon=True, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)

    save_figure(fig, os.path.join(output_dir, "sweep_slack_completed"))
    plt.close(fig)


# =========================
# Figure 3: per-instance variance / boxplots
# =========================

def plot_instance_ratio_boxplot(instance_csv: str, mode: str, output_dir: str = "figures"):
    df = pd.read_csv(instance_csv)
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()

    fig, ax = plt.subplots(figsize=(7.4, 4.4))

    if mode == "n":
        x_col = "n"
        title = "Per-instance ratio-to-optimal distribution across problem sizes"
    elif mode == "slack":
        x_col = "slack_name"
        title = "Per-instance ratio-to-optimal distribution across slack regimes"
        slack_order = ["tight", "medium", "loose"]
        df["slack_name"] = pd.Categorical(df["slack_name"], categories=slack_order, ordered=True)
    else:
        raise ValueError("mode must be 'n' or 'slack'")

    # Usually exclude optimal from boxplot since it's always 1.0
    df = df[df["algorithm"] != "bruteforce_opt"].copy()

    sns.boxplot(
        data=df,
        x=x_col,
        y="ratio_to_opt",
        hue="algorithm",
        hue_order=[a for a in ALGO_ORDER if a != "bruteforce_opt"],
        palette={a: ALGO_COLORS[a] for a in ALGO_ORDER if a != "bruteforce_opt"},
        width=0.75,
        linewidth=0.8,
        fliersize=2.5,
        ax=ax,
    )

    ax.set_xlabel("Problem size" if mode == "n" else "Slack regime")
    ax.set_ylabel("Ratio to optimal")
    ax.set_title(title)
    ax.set_ylim(0.0, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    new_labels = [ALGO_LABELS.get(label, label) for label in labels]
    ax.legend(handles, new_labels, title=None, frameon=True, loc="lower left", ncol=2)

    ax.grid(True, axis="y", alpha=0.3)

    out_name = "boxplot_ratio_by_n" if mode == "n" else "boxplot_ratio_by_slack"
    save_figure(fig, os.path.join(output_dir, out_name))
    plt.close(fig)


# =========================
# Main
# =========================

def main():
    setup_plot_style()

    results_dir = "results"
    output_dir = "figures"
    ensure_dir(output_dir)

    sweep_n_summary = os.path.join(results_dir, "sweep_n_with_opt_summary.csv")
    sweep_n_instances = os.path.join(results_dir, "sweep_n_with_opt_instances.csv")
    sweep_slack_summary = os.path.join(results_dir, "sweep_slack_with_opt_summary.csv")
    sweep_slack_instances = os.path.join(results_dir, "sweep_slack_with_opt_instances.csv")

    if os.path.exists(sweep_n_summary):
        plot_sweep_n_ratio(sweep_n_summary, output_dir)
        plot_sweep_n_runtime(sweep_n_summary, output_dir)

    if os.path.exists(sweep_slack_summary):
        plot_sweep_slack_ratio(sweep_slack_summary, output_dir)
        plot_sweep_slack_completed(sweep_slack_summary, output_dir)

    if os.path.exists(sweep_n_instances):
        plot_instance_ratio_boxplot(sweep_n_instances, mode="n", output_dir=output_dir)

    if os.path.exists(sweep_slack_instances):
        plot_instance_ratio_boxplot(sweep_slack_instances, mode="slack", output_dir=output_dir)


if __name__ == "__main__":
    main()