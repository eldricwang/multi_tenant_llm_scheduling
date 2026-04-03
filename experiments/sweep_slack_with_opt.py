import csv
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


def run_sweep_slack_with_opt(
    slack_settings=None,
    n=10,
    num_instances=20,
    B=2.0,
    seed_offset=0,
    output_dir="results",
):
    if slack_settings is None:
        slack_settings = {
            "tight": (1.0, 1.2),
            "medium": (1.0, 2.0),
            "loose": (2.0, 3.0),
        }

    algorithms = [
        BruteForceOptimalScheduler(),
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
        PaperApproxScheduler(),
        GreedyHybridSwapScheduler(),
        GreedyHybridEnsembleScheduler(),
    ]

    print("=== Sweep over slack ranges with optimal benchmark ===")
    print(f"n = {n}, num_instances_per_setting = {num_instances}, B = {B}")
    print()

    summary_rows = []
    instance_rows = []

    for slack_name, slack_range in slack_settings.items():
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

                row = {
                    "experiment": "sweep_slack_with_opt",
                    "slack_name": slack_name,
                    "slack_lo": slack_range[0],
                    "slack_hi": slack_range[1],
                    "n": n,
                    "instance_id": i,
                    "seed": seed,
                    "B": B,
                    "algorithm": res.algorithm_name,
                    "total_value": res.total_value,
                    "num_completed": res.num_completed,
                    "ratio_to_opt": ratio,
                    "runtime_sec": res.runtime_sec,
                }
                instance_rows.append(row)

                records[res.algorithm_name].append(row)

        print(f"--- {slack_name} slack | slack_range = {slack_range} ---")
        print(
            f"{'algorithm':<24}"
            f"{'avg_value':>12}"
            f"{'avg_completed':>16}"
            f"{'avg_ratio_to_opt':>20}"
            f"{'avg_runtime_sec':>18}"
        )
        print("-" * 90)

        rows_for_setting = []
        for alg in algorithms:
            name = alg.name
            vals = records[name]

            avg_value = sum(x["total_value"] for x in vals) / len(vals)
            avg_completed = sum(x["num_completed"] for x in vals) / len(vals)
            avg_ratio = sum(x["ratio_to_opt"] for x in vals) / len(vals)
            avg_runtime = sum(x["runtime_sec"] for x in vals) / len(vals)

            summary_row = {
                "experiment": "sweep_slack_with_opt",
                "slack_name": slack_name,
                "slack_lo": slack_range[0],
                "slack_hi": slack_range[1],
                "n": n,
                "num_instances": num_instances,
                "B": B,
                "algorithm": name,
                "avg_value": avg_value,
                "avg_completed": avg_completed,
                "avg_ratio_to_opt": avg_ratio,
                "avg_runtime_sec": avg_runtime,
            }
            summary_rows.append(summary_row)
            rows_for_setting.append(summary_row)

        rows_for_setting = sorted(
            rows_for_setting,
            key=lambda x: (x["algorithm"] != "bruteforce_opt", -x["avg_ratio_to_opt"], -x["avg_value"])
        )

        for row in rows_for_setting:
            print(
                f"{row['algorithm']:<24}"
                f"{row['avg_value']:>12.4f}"
                f"{row['avg_completed']:>16.4f}"
                f"{row['avg_ratio_to_opt']:>20.4f}"
                f"{row['avg_runtime_sec']:>18.6f}"
            )
        print()

    summary_path = os.path.join(output_dir, "sweep_slack_with_opt_summary.csv")
    instance_path = os.path.join(output_dir, "sweep_slack_with_opt_instances.csv")

    write_csv(
        summary_path,
        summary_rows,
        fieldnames=[
            "experiment", "slack_name", "slack_lo", "slack_hi", "n",
            "num_instances", "B", "algorithm",
            "avg_value", "avg_completed", "avg_ratio_to_opt", "avg_runtime_sec"
        ],
    )

    write_csv(
        instance_path,
        instance_rows,
        fieldnames=[
            "experiment", "slack_name", "slack_lo", "slack_hi", "n",
            "instance_id", "seed", "B", "algorithm",
            "total_value", "num_completed", "ratio_to_opt", "runtime_sec"
        ],
    )

    print(f"Saved summary CSV to:  {summary_path}")
    print(f"Saved instance CSV to: {instance_path}")


if __name__ == "__main__":
    run_sweep_slack_with_opt(
        slack_settings={
            "tight": (1.0, 1.2),
            "medium": (1.0, 2.0),
            "loose": (2.0, 3.0),
        },
        n=10,
        num_instances=20,
        B=2.0,
        seed_offset=0,
        output_dir="results",
    )