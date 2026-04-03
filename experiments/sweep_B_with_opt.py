import csv
import math
import os
from collections import defaultdict

from core.generator import generate_random_instance
from algorithms.bruteforce_opt import BruteForceOptimalScheduler
from algorithms.greedy_value import GreedyValueScheduler
from algorithms.greedy_density import GreedyDensityScheduler
from algorithms.greedy_deadline import GreedyDeadlineScheduler
from algorithms.paper_approx import PaperApproxScheduler
from algorithms.greedy_hybrid_swap import GreedyHybridSwapScheduler
from algorithms.greedy_hybrid_ensemble import GreedyHybridEnsembleScheduler


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def std(xs):
    if len(xs) <= 1:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ci95(xs):
    if len(xs) <= 1:
        return 0.0
    return 1.96 * std(xs) / math.sqrt(len(xs))


def run_sweep_B_with_opt(
    B_values=(1.0, 1.5, 2.0, 3.0, 5.0),
    n=10,
    num_instances=50,
    seed_offset=0,
    slack_range=(1.0, 2.0),
    output_dir="results",
):
    algorithms = [
        BruteForceOptimalScheduler(),
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
        PaperApproxScheduler(),
        GreedyHybridSwapScheduler(),
        GreedyHybridEnsembleScheduler(),
    ]

    print("=== Sweep over B with optimal benchmark ===")
    print(f"n = {n}, num_instances_per_B = {num_instances}, slack_range = {slack_range}")
    print()

    instance_rows = []
    summary_rows = []

    for B in B_values:
        records = defaultdict(list)

        for i in range(num_instances):
            seed = seed_offset + i
            inst = generate_random_instance(
                n=n,
                B=B,
                seed=seed,
                slack_range=slack_range,
            )

            results = []
            opt_value = None

            for alg in algorithms:
                res = alg.solve(inst)
                results.append(res)
                if res.algorithm_name == "bruteforce_opt":
                    opt_value = res.total_value

            if opt_value is None:
                raise RuntimeError("Optimal algorithm result not found.")

            for res in results:
                ratio = (res.total_value / opt_value) if opt_value > 1e-12 else 1.0
                gap = 1.0 - ratio
                regret = opt_value - res.total_value
                is_exact_opt = 1 if abs(res.total_value - opt_value) <= 1e-9 else 0

                row = {
                    "experiment": "sweep_B_with_opt",
                    "B": B,
                    "n": n,
                    "slack_lo": slack_range[0],
                    "slack_hi": slack_range[1],
                    "instance_id": i,
                    "seed": seed,
                    "algorithm": res.algorithm_name,
                    "total_value": res.total_value,
                    "num_completed": res.num_completed,
                    "runtime_sec": res.runtime_sec,
                    "opt_value": opt_value,
                    "ratio_to_opt": ratio,
                    "gap_to_opt": gap,
                    "regret": regret,
                    "is_exact_opt": is_exact_opt,
                }
                instance_rows.append(row)
                records[res.algorithm_name].append(row)

        print(f"--- B = {B} ---")
        print(
            f"{'algorithm':<24}"
            f"{'avg_ratio':>12}"
            f"{'exact_rate':>14}"
            f"{'avg_regret':>14}"
            f"{'avg_runtime':>14}"
        )
        print("-" * 80)

        rows_for_B = []
        for alg in algorithms:
            name = alg.name
            vals = records[name]

            ratios = [x["ratio_to_opt"] for x in vals]
            gaps = [x["gap_to_opt"] for x in vals]
            regrets = [x["regret"] for x in vals]
            runtimes = [x["runtime_sec"] for x in vals]
            completed = [x["num_completed"] for x in vals]
            values = [x["total_value"] for x in vals]
            exacts = [x["is_exact_opt"] for x in vals]

            summary_row = {
                "experiment": "sweep_B_with_opt",
                "B": B,
                "n": n,
                "slack_lo": slack_range[0],
                "slack_hi": slack_range[1],
                "num_instances": num_instances,
                "algorithm": name,

                "avg_value": mean(values),
                "std_value": std(values),
                "ci95_value": ci95(values),

                "avg_completed": mean(completed),
                "std_completed": std(completed),
                "ci95_completed": ci95(completed),

                "avg_runtime_sec": mean(runtimes),
                "std_runtime_sec": std(runtimes),
                "ci95_runtime_sec": ci95(runtimes),

                "avg_ratio_to_opt": mean(ratios),
                "std_ratio_to_opt": std(ratios),
                "ci95_ratio_to_opt": ci95(ratios),

                "avg_gap_to_opt": mean(gaps),
                "std_gap_to_opt": std(gaps),
                "ci95_gap_to_opt": ci95(gaps),

                "avg_regret": mean(regrets),
                "std_regret": std(regrets),
                "ci95_regret": ci95(regrets),

                "exact_match_rate": mean(exacts),
            }
            summary_rows.append(summary_row)
            rows_for_B.append(summary_row)

        rows_for_B = sorted(
            rows_for_B,
            key=lambda x: (x["algorithm"] != "bruteforce_opt", -x["avg_ratio_to_opt"], -x["exact_match_rate"])
        )

        for row in rows_for_B:
            print(
                f"{row['algorithm']:<24}"
                f"{row['avg_ratio_to_opt']:>12.4f}"
                f"{row['exact_match_rate']:>14.4f}"
                f"{row['avg_regret']:>14.4f}"
                f"{row['avg_runtime_sec']:>14.6f}"
            )
        print()

    summary_path = os.path.join(output_dir, "sweep_B_with_opt_summary.csv")
    instance_path = os.path.join(output_dir, "sweep_B_with_opt_instances.csv")

    write_csv(
        summary_path,
        summary_rows,
        fieldnames=[
            "experiment", "B", "n", "slack_lo", "slack_hi", "num_instances", "algorithm",
            "avg_value", "std_value", "ci95_value",
            "avg_completed", "std_completed", "ci95_completed",
            "avg_runtime_sec", "std_runtime_sec", "ci95_runtime_sec",
            "avg_ratio_to_opt", "std_ratio_to_opt", "ci95_ratio_to_opt",
            "avg_gap_to_opt", "std_gap_to_opt", "ci95_gap_to_opt",
            "avg_regret", "std_regret", "ci95_regret",
            "exact_match_rate",
        ],
    )

    write_csv(
        instance_path,
        instance_rows,
        fieldnames=[
            "experiment", "B", "n", "slack_lo", "slack_hi",
            "instance_id", "seed", "algorithm",
            "total_value", "num_completed", "runtime_sec", "opt_value",
            "ratio_to_opt", "gap_to_opt", "regret", "is_exact_opt",
        ],
    )

    print(f"Saved summary CSV to:  {summary_path}")
    print(f"Saved instance CSV to: {instance_path}")


if __name__ == "__main__":
    run_sweep_B_with_opt(
        B_values=(1.0, 1.5, 2.0, 3.0, 5.0),
        n=10,
        num_instances=50,
        seed_offset=0,
        slack_range=(1.0, 2.0),
        output_dir="results",
    )