from core.generator import generate_random_instance
from algorithms.greedy_value import GreedyValueScheduler
from algorithms.greedy_density import GreedyDensityScheduler
from algorithms.greedy_deadline import GreedyDeadlineScheduler
from algorithms.bruteforce_opt import BruteForceOptimalScheduler
from algorithms.paper_approx import PaperApproxScheduler
from algorithms.greedy_hybrid_swap import GreedyHybridSwapScheduler
from algorithms.greedy_hybrid_ensemble import GreedyHybridEnsembleScheduler

def main():
    algorithms = [
        # BruteForceOptimalScheduler(),
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
        PaperApproxScheduler(),
        GreedyHybridSwapScheduler(),
        GreedyHybridEnsembleScheduler(),
    ]
    opt_alg = BruteForceOptimalScheduler(max_n=20)

    seeds = list(range(10))  # small benchmark set

    aggregate = {
        alg.name: {
            "total_value_sum": 0.0,
            "num_completed_sum": 0.0,
            "runtime_sum": 0.0,
            "ratio_sum": 0.0,
            "num_runs": 0,
        }
        for alg in algorithms
    }

    opt_value_sum = 0.0
    opt_completed_sum = 0.0
    opt_runtime_sum = 0.0
    opt_num_runs = 0

    for seed in seeds:
        instance = generate_random_instance(
            n=15,   # keep small enough for brute force
            B=2.0,
            seed=seed,
            value_range=(1, 20),
            prefill_range=(1, 8),
            decode_range=(1, 12),
            slack_range=(1.0, 2.0),
        )

        opt_result = opt_alg.solve(instance)
        opt_value = opt_result.total_value

        opt_value_sum += opt_result.total_value
        opt_completed_sum += opt_result.num_completed
        opt_runtime_sum += opt_result.runtime_sec
        opt_num_runs += 1

        for alg in algorithms:
            result = alg.solve(instance)

            ratio = 1.0 if opt_value == 0 else (result.total_value / opt_value)

            stats = aggregate[alg.name]
            stats["total_value_sum"] += result.total_value
            stats["num_completed_sum"] += result.num_completed
            stats["runtime_sum"] += result.runtime_sec
            stats["ratio_sum"] += ratio
            stats["num_runs"] += 1

    print(f"=== Comparison Against Optimal over {len(seeds)} instances ===")
    header = (
        f"{'algorithm':<20} "
        f"{'avg_value':>12} "
        f"{'avg_completed':>15} "
        f"{'avg_ratio_to_opt':>18} "
        f"{'avg_runtime_sec':>18}"
    )
    print(header)
    print("-" * len(header))

    # print exact solver first
    print(
        f"{opt_alg.name:<20} "
        f"{(opt_value_sum / opt_num_runs):>12.4f} "
        f"{(opt_completed_sum / opt_num_runs):>15.4f} "
        f"{1.0:>18.4f} "
        f"{(opt_runtime_sum / opt_num_runs):>18.6f}"
    )

    for alg in algorithms:
        stats = aggregate[alg.name]
        num_runs = stats["num_runs"]

        avg_value = stats["total_value_sum"] / num_runs
        avg_completed = stats["num_completed_sum"] / num_runs
        avg_ratio = stats["ratio_sum"] / num_runs
        avg_runtime = stats["runtime_sum"] / num_runs

        print(
            f"{alg.name:<20} "
            f"{avg_value:>12.4f} "
            f"{avg_completed:>15.4f} "
            f"{avg_ratio:>18.4f} "
            f"{avg_runtime:>18.6f}"
        )


if __name__ == "__main__":
    main()