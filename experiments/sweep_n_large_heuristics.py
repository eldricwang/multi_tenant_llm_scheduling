import csv
import math
import os
from collections import defaultdict

from core.generator import generate_random_instance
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


def run_sweep_n_large_heuristics(
    n_values=(20, 50, 100, 200),
    B=2.0,
    num_instances=100,
    seed_offset=10000,
    slack_range=(1.0, 2.0),
    output_dir="results",
):
    algorithms = [
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
        PaperApproxScheduler(),
        GreedyHybridSwapScheduler(),
        GreedyHybridEnsembleScheduler(),
    ]

    print("=== Large-scale sweep over n (heuristics only) ===")
    print(f"B = {B}, num_instances_per_n = {num_instances}, slack_range = {slack_range}")
    print()

    instance_rows = []
    summary_rows = []
    relative_rows = []

    for n in n_values:
        records = defaultdict(list)
        rows_by_instance_algo = {}

        for i in range(num_instances):
            seed = seed_offset + i
            inst = generate_random_instance(
                n=n,
                B=B,
                seed=seed,
                slack_range=slack_range,
            )

            ensemble_value = None
            current_results = []

            for alg in algorithms:
                res = alg.solve(inst)
                current_results.append(res)
                if res.algorithm_name == "greedy_hybrid_ensemble":
                    ensemble_value = res.total_value

            if ensemble_value is None:
                raise RuntimeError("Ensemble result not found.")

            for res in current_results:
                value_per_completed = (
                    res.total_value / res.num_completed if res.num_completed > 0 else 0.0
                )
                relative_to_ensemble = (
                    res.total_value / ensemble_value if ensemble_value > 1e-12 else 1.0
                )

                row = {
                    "experiment": "sweep_n_large_heuristics",
                    "n": n,
                    "B": B,
                    "slack_lo": slack_range[0],
                    "slack_hi": slack_range[1],
                    "instance_id": i,
                    "seed": seed,
                    "algorithm": res.algorithm_name,
                    "total_value": res.total_value,
                    "num_completed": res.num_completed,
                    "runtime_sec": res.runtime_sec,
                    "value_per_completed": value_per_completed,
                    "relative_to_ensemble": relative_to_ensemble,
                }
                instance_rows.append(row)
                records[res.algorithm_name].append(row)
                rows_by_instance_algo[(i, res.algorithm_name)] = row

        print(f"--- n = {n} ---")
        print(
            f"{'algorithm':<24}"
            f"{'avg_value':>12}"
            f"{'avg_completed':>16}"
            f"{'avg_rel_ens':>14}"
            f"{'avg_runtime':>14}"
        )
        print("-" * 84)

        rows_for_n = []
        for alg in algorithms:
            name = alg.name
            vals = records[name]

            values = [x["total_value"] for x in vals]
            completed = [x["num_completed"] for x in vals]
            runtimes = [x["runtime_sec"] for x in vals]
            vpc = [x["value_per_completed"] for x in vals]
            rel = [x["relative_to_ensemble"] for x in vals]

            summary_row = {
                "experiment": "sweep_n_large_heuristics",
                "n": n,
                "B": B,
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

                "avg_value_per_completed": mean(vpc),
                "std_value_per_completed": std(vpc),
                "ci95_value_per_completed": ci95(vpc),

                "avg_relative_to_ensemble": mean(rel),
                "std_relative_to_ensemble": std(rel),
                "ci95_relative_to_ensemble": ci95(rel),
            }
            summary_rows.append(summary_row)
            rows_for_n.append(summary_row)

        rows_for_n = sorted(
            rows_for_n,
            key=lambda x: (-x["avg_relative_to_ensemble"], -x["avg_value"])
        )

        for row in rows_for_n:
            print(
                f"{row['algorithm']:<24}"
                f"{row['avg_value']:>12.4f}"
                f"{row['avg_completed']:>16.4f}"
                f"{row['avg_relative_to_ensemble']:>14.4f}"
                f"{row['avg_runtime_sec']:>14.6f}"
            )
        print()

    # relative summary by (n, algorithm) is already in summary_rows
    summary_path = os.path.join(output_dir, "sweep_n_large_heuristics_summary.csv")
    instance_path = os.path.join(output_dir, "sweep_n_large_heuristics_instances.csv")

    write_csv(
        summary_path,
        summary_rows,
        fieldnames=[
            "experiment", "n", "B", "slack_lo", "slack_hi", "num_instances", "algorithm",
            "avg_value", "std_value", "ci95_value",
            "avg_completed", "std_completed", "ci95_completed",
            "avg_runtime_sec", "std_runtime_sec", "ci95_runtime_sec",
            "avg_value_per_completed", "std_value_per_completed", "ci95_value_per_completed",
            "avg_relative_to_ensemble", "std_relative_to_ensemble", "ci95_relative_to_ensemble",
        ],
    )

    write_csv(
        instance_path,
        instance_rows,
        fieldnames=[
            "experiment", "n", "B", "slack_lo", "slack_hi",
            "instance_id", "seed", "algorithm",
            "total_value", "num_completed", "runtime_sec",
            "value_per_completed", "relative_to_ensemble",
        ],
    )

    print(f"Saved summary CSV to:  {summary_path}")
    print(f"Saved instance CSV to: {instance_path}")


if __name__ == "__main__":
    run_sweep_n_large_heuristics(
        n_values=(20, 50, 100, 200),
        B=2.0,
        num_instances=100,
        seed_offset=10000,
        slack_range=(1.0, 2.0),
        output_dir="results",
    )