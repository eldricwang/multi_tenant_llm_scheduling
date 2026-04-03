import time
from itertools import combinations
from typing import List

from core.instance import Instance, Request
from core.feasibility import is_feasible_schedule
from algorithms.base import BaseScheduler, AlgorithmResult


class BruteForceOptimalScheduler(BaseScheduler):
    """
    Exact solver for small instances by enumerating all subsets.

    Warning:
        Exponential-time algorithm. Use only for small n.
    """

    def __init__(self, max_n: int = 20):
        super().__init__(name="bruteforce_opt")
        self.max_n = max_n

    def solve(self, instance: Instance) -> AlgorithmResult:
        start_time = time.time()

        preprocessed = instance.preprocess()
        requests = preprocessed.requests

        if len(requests) > self.max_n:
            raise ValueError(
                f"BruteForceOptimalScheduler supports at most {self.max_n} "
                f"requests after preprocess, got {len(requests)}."
            )

        best_subset: List[Request] = []
        best_value = float("-inf")

        n = len(requests)

        for k in range(n + 1):
            for subset in combinations(requests, k):
                subset_list = list(subset)

                if is_feasible_schedule(subset_list, preprocessed.B):
                    total_value = sum(req.value for req in subset_list)

                    if total_value > best_value:
                        best_value = total_value
                        best_subset = subset_list

        return self._build_result(
            instance=instance,
            selected_requests=best_subset,
            start_time=start_time,
            extra_meta={
                "num_candidates_after_preprocess": len(preprocessed.requests),
                "num_filtered_in_preprocess": instance.n - len(preprocessed.requests),
                "max_n": self.max_n,
                "is_exact": True,
            },
        )