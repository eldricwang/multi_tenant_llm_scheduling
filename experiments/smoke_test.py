from core.generator import generate_random_instance
from algorithms.greedy_value import GreedyValueScheduler
from algorithms.greedy_density import GreedyDensityScheduler
from algorithms.greedy_deadline import GreedyDeadlineScheduler


def main():
    instance = generate_random_instance(
        n=20,
        B=2.0,
        seed=123,
        value_range=(1, 20),
        prefill_range=(1, 8),
        decode_range=(1, 12),
        slack_range=(1.0, 2.0),
    )

    print("=== Instance Summary ===")
    print(instance.summary())
    print()

    algorithms = [
        GreedyValueScheduler(),
        GreedyDensityScheduler(),
        GreedyDeadlineScheduler(),
    ]

    print("=== Algorithm Results ===")
    for alg in algorithms:
        result = alg.solve(instance)
        print(result.to_dict())


if __name__ == "__main__":
    main()