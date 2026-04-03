import time
from typing import Dict, List, Tuple

from algorithms.base import BaseScheduler, AlgorithmResult
from core.feasibility import is_feasible_schedule
from core.instance import Instance, Request


class GreedyHybridSwapScheduler(BaseScheduler):
    """
    A practical heuristic scheduler for experiments.

    Main ideas:
    - use combined workload w_i = p_i^P + p_i^D / B
    - rank requests by a hybrid score combining:
        * normalized value density
        * normalized raw value
        * normalized tightness penalty
    - greedily admit requests in descending score order
    - if direct admission fails, try one-for-one swap
    - run a final local improvement pass

    This algorithm is designed for strong empirical performance,
    not for approximation guarantees.
    """

    def __init__(
        self,
        weight_density: float = 0.50,
        weight_value: float = 0.35,
        weight_tightness_penalty: float = 0.15,
        enable_swap: bool = True,
        enable_local_improvement: bool = True,
    ):
        super().__init__(name="greedy_hybrid_swap")
        self.weight_density = weight_density
        self.weight_value = weight_value
        self.weight_tightness_penalty = weight_tightness_penalty
        self.enable_swap = enable_swap
        self.enable_local_improvement = enable_local_improvement

    def solve(self, instance: Instance) -> AlgorithmResult:
        start_time = time.time()

        preprocessed = instance.preprocess()
        B = preprocessed.B
        requests = preprocessed.requests

        if not requests:
            return self._build_result(
                instance=instance,
                selected_requests=[],
                start_time=start_time,
                extra_meta={
                    "num_candidates_after_preprocess": 0,
                    "num_filtered_in_preprocess": instance.n,
                    "weight_density": self.weight_density,
                    "weight_value": self.weight_value,
                    "weight_tightness_penalty": self.weight_tightness_penalty,
                    "enable_swap": self.enable_swap,
                    "enable_local_improvement": self.enable_local_improvement,
                    "num_swaps_accepted": 0,
                    "num_local_improvements": 0,
                },
            )

        scored_requests = self._score_requests(requests, B)
        ordered_requests = [req for req, _ in scored_requests]

        selected: List[Request] = []
        selected_ids = set()

        num_swaps_accepted = 0

        for req in ordered_requests:
            if req.req_id in selected_ids:
                continue

            if is_feasible_schedule(selected + [req], B):
                selected.append(req)
                selected_ids.add(req.req_id)
                continue

            if self.enable_swap:
                improved, new_selected = self._try_one_for_one_swap(
                    selected=selected,
                    incoming=req,
                    B=B,
                )
                if improved:
                    num_swaps_accepted += 1
                    selected = new_selected
                    selected_ids = {r.req_id for r in selected}

        num_local_improvements = 0
        if self.enable_local_improvement:
            selected, num_local_improvements = self._local_improvement(
                selected=selected,
                all_requests=ordered_requests,
                B=B,
            )

        return self._build_result(
            instance=instance,
            selected_requests=selected,
            start_time=start_time,
            extra_meta={
                "num_candidates_after_preprocess": len(requests),
                "num_filtered_in_preprocess": instance.n - len(requests),
                "weight_density": self.weight_density,
                "weight_value": self.weight_value,
                "weight_tightness_penalty": self.weight_tightness_penalty,
                "enable_swap": self.enable_swap,
                "enable_local_improvement": self.enable_local_improvement,
                "num_swaps_accepted": num_swaps_accepted,
                "num_local_improvements": num_local_improvements,
            },
        )

    def _score_requests(
        self,
        requests: List[Request],
        B: float,
    ) -> List[Tuple[Request, float]]:
        features = []
        for req in requests:
            w = max(req.combined_workload(B), 1e-9)
            density = req.value / w
            tightness = w / max(req.deadline, 1e-9)
            features.append((req, density, req.value, tightness))

        densities = [x[1] for x in features]
        values = [x[2] for x in features]
        tightnesses = [x[3] for x in features]

        density_min, density_max = min(densities), max(densities)
        value_min, value_max = min(values), max(values)
        tight_min, tight_max = min(tightnesses), max(tightnesses)

        scored = []
        for req, density, value, tightness in features:
            density_norm = self._normalize(density, density_min, density_max)
            value_norm = self._normalize(value, value_min, value_max)
            tight_norm = self._normalize(tightness, tight_min, tight_max)

            score = (
                self.weight_density * density_norm
                + self.weight_value * value_norm
                - self.weight_tightness_penalty * tight_norm
            )

            scored.append((req, score, density, value, req.deadline))

        scored.sort(
            key=lambda x: (
                -x[1],   # larger score first
                -x[2],   # larger density first
                -x[3],   # larger value first
                x[4],    # earlier deadline first
            )
        )

        return [(req, score) for req, score, _, _, _ in scored]

    def _try_one_for_one_swap(
        self,
        selected: List[Request],
        incoming: Request,
        B: float,
    ) -> Tuple[bool, List[Request]]:
        """
        Try replacing one selected request with the incoming request.
        Accept the best improving feasible swap.
        """
        best_selected = selected
        best_gain = 0.0
        improved = False

        for idx, old_req in enumerate(selected):
            candidate = selected[:idx] + selected[idx + 1:] + [incoming]
            if not is_feasible_schedule(candidate, B):
                continue

            gain = incoming.value - old_req.value
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_selected = candidate
                improved = True

        return improved, best_selected

    def _local_improvement(
        self,
        selected: List[Request],
        all_requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], int]:
        """
        One pass of local improvement:
        - try direct additions of unselected requests
        - if impossible, try best one-for-one replacement
        Repeat until no improvement in a full pass.
        """
        current = list(selected)
        current_ids = {r.req_id for r in current}
        num_improvements = 0

        improved = True
        while improved:
            improved = False

            for req in all_requests:
                if req.req_id in current_ids:
                    continue

                # direct add
                if is_feasible_schedule(current + [req], B):
                    current.append(req)
                    current_ids.add(req.req_id)
                    num_improvements += 1
                    improved = True
                    break

                # one-for-one improving replacement
                swap_improved, new_current = self._try_one_for_one_swap(
                    selected=current,
                    incoming=req,
                    B=B,
                )
                if swap_improved:
                    current = new_current
                    current_ids = {r.req_id for r in current}
                    num_improvements += 1
                    improved = True
                    break

        return current, num_improvements

    @staticmethod
    def _normalize(x: float, xmin: float, xmax: float) -> float:
        if xmax - xmin <= 1e-12:
            return 1.0
        return (x - xmin) / (xmax - xmin)