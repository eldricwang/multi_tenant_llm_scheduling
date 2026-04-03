import time
from typing import List

from core.instance import Instance, Request
from core.feasibility import can_append_request
from algorithms.base import BaseScheduler, AlgorithmResult


class GreedyDeadlineScheduler(BaseScheduler):
    """
    Greedy baseline:
    sort requests by earliest deadline first (EDF-like),
    and admit a request if feasibility is preserved.
    """

    def __init__(self):
        super().__init__(name="greedy_deadline")

    def solve(self, instance: Instance) -> AlgorithmResult:
        start_time = time.time()

        preprocessed = instance.preprocess()

        candidates: List[Request] = sorted(
            preprocessed.requests,
            key=lambda r: (r.deadline, r.req_id)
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