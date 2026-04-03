import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def main():
    input_path = "results/sweep_n_with_opt.csv"
    output_path = "results/plot_ratio_vs_n.png"

    # data[algorithm][n] = list of ratio_to_opt values
    data = defaultdict(lambda: defaultdict(list))

    with open(input_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            algorithm = row["algorithm"]
            n = int(row["n"])
            ratio = float(row["ratio_to_opt"])

            # usually skip plotting brute force on ratio since it's always 1.0,
            # but we can keep it if we want a reference line
            data[algorithm][n].append(ratio)

    plt.figure(figsize=(8, 5))

    for algorithm, by_n in sorted(data.items()):
        n_values = sorted(by_n.keys())
        avg_ratios = [
            sum(by_n[n]) / len(by_n[n])
            for n in n_values
        ]

        plt.plot(n_values, avg_ratios, marker="o", label=algorithm)

    plt.xlabel("Number of requests (n)")
    plt.ylabel("Average ratio to optimal")
    plt.title("Algorithm quality vs instance size")
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    plt.savefig(output_path, dpi=200)
    print(f"Saved plot to: {output_path}")

    # Optional: also show interactively
    # plt.show()


if __name__ == "__main__":
    main()