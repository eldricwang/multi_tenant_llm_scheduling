import time
from itertools import combinations
from typing import Callable, Dict, List, Tuple

from algorithms.base import BaseScheduler, AlgorithmResult
from core.feasibility import is_feasible_schedule
from core.instance import Instance, Request


class GreedyHybridEnsembleScheduler(BaseScheduler):
    """
    A stronger practical heuristic using multiple request orderings
    and local improvement.

    For each ordering:
      1. greedy admission
      2. one-for-one swap during construction
      3. fill pass
      4. local improvement with one-for-one swaps
      5. optional two-for-one insertion improvement

    Return the best feasible solution among all orderings.
    """

    def __init__(
        self,
        enable_swap: bool = True,
        enable_two_for_one: bool = True,
        enable_fill_pass: bool = True,
        enable_local_improvement: bool = True,
    ):
        super().__init__(name="greedy_hybrid_ensemble")
        self.enable_swap = enable_swap
        self.enable_two_for_one = enable_two_for_one
        self.enable_fill_pass = enable_fill_pass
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
                    "num_orderings_tested": 0,
                    "best_ordering_name": None,
                    "enable_swap": self.enable_swap,
                    "enable_two_for_one": self.enable_two_for_one,
                    "enable_fill_pass": self.enable_fill_pass,
                    "enable_local_improvement": self.enable_local_improvement,
                },
            )

        orderings = self._build_orderings(requests, B)

        best_selected: List[Request] = []
        best_value = 0.0
        best_meta: Dict = {}

        for ordering_name, ordered_requests in orderings:
            selected, ordering_meta = self._run_single_ordering(
                ordered_requests=ordered_requests,
                B=B,
            )
            total_value = sum(r.value for r in selected)

            if total_value > best_value + 1e-12:
                best_value = total_value
                best_selected = selected
                best_meta = {
                    "best_ordering_name": ordering_name,
                    **ordering_meta,
                }

        return self._build_result(
            instance=instance,
            selected_requests=best_selected,
            start_time=start_time,
            extra_meta={
                "num_candidates_after_preprocess": len(requests),
                "num_filtered_in_preprocess": instance.n - len(requests),
                "num_orderings_tested": len(orderings),
                "enable_swap": self.enable_swap,
                "enable_two_for_one": self.enable_two_for_one,
                "enable_fill_pass": self.enable_fill_pass,
                "enable_local_improvement": self.enable_local_improvement,
                **best_meta,
            },
        )

    def _build_orderings(
        self,
        requests: List[Request],
        B: float,
    ) -> List[Tuple[str, List[Request]]]:
        annotated = []
        for req in requests:
            w = max(req.combined_workload(B), 1e-9)
            density = req.value / w
            tightness = w / max(req.deadline, 1e-9)
            slack = max(req.deadline - w, 0.0)
            value_sqrt_w = req.value / (w ** 0.5)
            annotated.append({
                "req": req,
                "w": w,
                "density": density,
                "tightness": tightness,
                "slack": slack,
                "value": req.value,
                "deadline": req.deadline,
                "value_sqrt_w": value_sqrt_w,
            })

        def sort_by(name: str, key_fn: Callable[[Dict], Tuple]) -> Tuple[str, List[Request]]:
            items = sorted(annotated, key=key_fn)
            return name, [x["req"] for x in items]

        orderings = [
            sort_by(
                "hybrid_1",
                lambda x: (
                    -(0.50 * self._norm_feature(annotated, "density", x["density"])
                      + 0.35 * self._norm_feature(annotated, "value", x["value"])
                      - 0.15 * self._norm_feature(annotated, "tightness", x["tightness"])),
                    -x["density"],
                    -x["value"],
                    x["deadline"],
                ),
            ),
            sort_by(
                "hybrid_2",
                lambda x: (
                    -(0.60 * self._norm_feature(annotated, "density", x["density"])
                      + 0.25 * self._norm_feature(annotated, "value", x["value"])
                      - 0.15 * self._norm_feature(annotated, "tightness", x["tightness"])),
                    -x["density"],
                    -x["value"],
                    x["deadline"],
                ),
            ),
            sort_by(
                "density",
                lambda x: (-x["density"], -x["value"], x["deadline"]),
            ),
            sort_by(
                "value",
                lambda x: (-x["value"], -x["density"], x["deadline"]),
            ),
            sort_by(
                "value_sqrt_w",
                lambda x: (-x["value_sqrt_w"], -x["value"], x["deadline"]),
            ),
            sort_by(
                "low_tightness_density",
                lambda x: (x["tightness"], -x["density"], -x["value"], x["deadline"]),
            ),
            sort_by(
                "earliest_deadline_density",
                lambda x: (x["deadline"], -x["density"], -x["value"]),
            ),
            sort_by(
                "high_slack_density",
                lambda x: (-x["slack"], -x["density"], -x["value"], x["deadline"]),
            ),
        ]

        return orderings

    def _run_single_ordering(
        self,
        ordered_requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], Dict]:
        selected: List[Request] = []
        selected_ids = set()

        num_swaps_accepted = 0
        num_fill_added = 0
        num_local_improvements = 0
        num_two_for_one_improvements = 0

        # Construction phase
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
                    selected = new_selected
                    selected_ids = {r.req_id for r in selected}
                    num_swaps_accepted += 1

        # Fill pass
        if self.enable_fill_pass:
            selected, added = self._fill_pass(selected, ordered_requests, B)
            selected_ids = {r.req_id for r in selected}
            num_fill_added += added

        # Local improvement
        if self.enable_local_improvement:
            selected, improvements = self._local_improvement(selected, ordered_requests, B)
            selected_ids = {r.req_id for r in selected}
            num_local_improvements += improvements

        # Two-for-one improvement
        if self.enable_two_for_one:
            selected, improvements = self._two_for_one_improvement(selected, ordered_requests, B)
            selected_ids = {r.req_id for r in selected}
            num_two_for_one_improvements += improvements

        # Final fill pass again, often helps after replacements
        if self.enable_fill_pass:
            selected, added = self._fill_pass(selected, ordered_requests, B)
            num_fill_added += added

        return selected, {
            "num_swaps_accepted": num_swaps_accepted,
            "num_fill_added": num_fill_added,
            "num_local_improvements": num_local_improvements,
            "num_two_for_one_improvements": num_two_for_one_improvements,
        }

    def _fill_pass(
        self,
        selected: List[Request],
        all_requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], int]:
        current = list(selected)
        current_ids = {r.req_id for r in current}
        added = 0

        for req in all_requests:
            if req.req_id in current_ids:
                continue
            if is_feasible_schedule(current + [req], B):
                current.append(req)
                current_ids.add(req.req_id)
                added += 1

        return current, added

    def _local_improvement(
        self,
        selected: List[Request],
        all_requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], int]:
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

                # one-for-one swap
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

    def _try_one_for_one_swap(
        self,
        selected: List[Request],
        incoming: Request,
        B: float,
    ) -> Tuple[bool, List[Request]]:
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

    def _two_for_one_improvement(
        self,
        selected: List[Request],
        all_requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], int]:
        current = list(selected)
        current_ids = {r.req_id for r in current}
        improvements = 0

        improved = True
        while improved:
            improved = False

            unselected = [r for r in all_requests if r.req_id not in current_ids]

            for incoming in unselected:
                best_gain = 0.0
                best_candidate = None

                # remove one or two selected requests
                for k in [1, 2]:
                    for removed_tuple in combinations(current, k):
                        removed_ids = {r.req_id for r in removed_tuple}
                        candidate = [r for r in current if r.req_id not in removed_ids] + [incoming]

                        if not is_feasible_schedule(candidate, B):
                            continue

                        removed_value = sum(r.value for r in removed_tuple)
                        gain = incoming.value - removed_value

                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_candidate = candidate

                if best_candidate is not None:
                    current = best_candidate
                    current_ids = {r.req_id for r in current}
                    improvements += 1
                    improved = True
                    break

        return current, improvements

    @staticmethod
    def _norm_feature(annotated: List[Dict], key: str, value: float) -> float:
        vals = [x[key] for x in annotated]
        vmin, vmax = min(vals), max(vals)
        if vmax - vmin <= 1e-12:
            return 1.0
        return (value - vmin) / (vmax - vmin)