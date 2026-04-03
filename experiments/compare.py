from collections import defaultdict

from core.generator import generate_random_instance
from algorithms.greedy_value import GreedyValueScheduler
from algorithms.greedy_density import GreedyDensityScheduler
from algorithms.greedy_deadline import GreedyDeadlineScheduler


def main():
    algorithms = [
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
    ]

    seeds = list(range(10))  # 10 random instances

    aggregate = {
        alg.name: {
            "total_value_sum": 0.0,
            "num_completed_sum": 0.0,
            "runtime_sum": 0.0,
            "num_runs": 0,
        }
        for alg in algorithms
    }

    for seed in seeds:
        instance = generate_random_instance(
            n=50,
            B=2.0,
            seed=seed,
            value_range=(1, 20),
            prefill_range=(1, 8),
            decode_range=(1, 12),
            slack_range=(1.0, 2.0),
        )

        for alg in algorithms:
            result = alg.solve(instance)
            stats = aggregate[alg.name]
            stats["total_value_sum"] += result.total_value
            stats["num_completed_sum"] += result.num_completed
            stats["runtime_sum"] += result.runtime_sec
            stats["num_runs"] += 1

    print("=== Average Performance over", len(seeds), "instances ===")
    header = f"{'algorithm':<20} {'avg_value':>12} {'avg_completed':>15} {'avg_runtime_sec':>18}"
    print(header)
    print("-" * len(header))

    for alg in algorithms:
        stats = aggregate[alg.name]
        num_runs = stats["num_runs"]
        avg_value = stats["total_value_sum"] / num_runs
        avg_completed = stats["num_completed_sum"] / num_runs
        avg_runtime = stats["runtime_sum"] / num_runs

        print(
            f"{alg.name:<20} "
            f"{avg_value:>12.4f} "
            f"{avg_completed:>15.4f} "
            f"{avg_runtime:>18.6f}"
        )


if __name__ == "__main__":
    main()