import time
from typing import List

from core.instance import Instance, Request
from core.feasibility import can_append_request
from algorithms.base import BaseScheduler, AlgorithmResult


class GreedyDensityScheduler(BaseScheduler):
    """
    Greedy baseline:
    sort requests by value density in descending order,
    where density = value / (p_prefill + p_decode / B),
    and admit a request if feasibility is preserved.
    """

    def __init__(self):
        super().__init__(name="greedy_density")

    def solve(self, instance: Instance) -> AlgorithmResult:
        start_time = time.time()

        preprocessed = instance.preprocess()

        def density(req: Request) -> float:
            workload = req.combined_workload(preprocessed.B)
            if workload <= 0:
                return float("inf")
            return req.value / workload

        candidates: List[Request] = sorted(
            preprocessed.requests,
            key=lambda r: (-density(r), r.deadline, r.req_id)
        )

        selected: List[Request] = []

        for req in candidates:
            if can_append_request(selected, req, preprocessed.B):
                selected.append(req)

        return self._build_result(
            instance=instance,
            selected_requests=selected,
            start_time=start_time,
            extra_meta={
                "num_candidates_after_preprocess": len(preprocessed.requests),
                "num_filtered_in_preprocess": instance.n - len(preprocessed.requests),
            },
        )