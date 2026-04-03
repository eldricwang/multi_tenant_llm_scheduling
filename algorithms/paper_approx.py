import math
import random
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linprog

from algorithms.base import BaseScheduler, AlgorithmResult
from core.feasibility import is_feasible_schedule, sort_by_deadline
from core.instance import Instance, Request
from core.lp_relaxation import solve_prefix_load_lp


class PaperApproxScheduler(BaseScheduler):
    """
    Prototype implementation of the paper's approximation framework.

    Implemented structure:
    - preprocess infeasible singleton requests
    - solve global prefix-load LP
    - split into absolute-small / absolute-heavy
    - small branch:
        * multiple random shifted dyadic phase decompositions
        * good-request filtering
        * per-phase restricted LP
        * randomized rounding + greedy filtering
        * take best phase, then best shift
    - heavy branch:
        * global dyadic deadline buckets
        * best singleton from best bucket
    - return better branch

    Notes:
    - This is a practical prototype faithful to the paper structure.
    - Final selected sets are guarded by is_feasible_schedule(...) for safety.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        gamma: float = 0.15,
        rounding_trials_per_phase: int = 20,
        num_random_shifts: int = 8,
        random_seed: int = 0,
    ):
        super().__init__(name="paper_approx")
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.rounding_trials_per_phase = rounding_trials_per_phase
        self.num_random_shifts = num_random_shifts
        self.random_seed = random_seed

        gamma_limit = beta * alpha / (1.0 + alpha)
        if gamma > gamma_limit + 1e-12:
            raise ValueError(
                f"gamma must satisfy gamma <= beta*alpha/(1+alpha). "
                f"Got gamma={gamma}, limit={gamma_limit}."
            )

    def solve(self, instance: Instance) -> AlgorithmResult:
        start_time = time.time()
        rng = random.Random(self.random_seed)

        preprocessed = instance.preprocess()
        B = preprocessed.B
        requests = preprocessed.requests

        if not requests:
            return self._build_result(
                instance=instance,
                selected_requests=[],
                start_time=start_time,
                extra_meta={
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma,
                    "lp_objective": 0.0,
                    "num_candidates_after_preprocess": 0,
                    "num_filtered_in_preprocess": instance.n,
                    "num_absolute_small": 0,
                    "num_absolute_heavy": 0,
                    "small_branch_value": 0.0,
                    "heavy_branch_value": 0.0,
                    "chosen_branch": "none",
                    "rounding_trials_per_phase": self.rounding_trials_per_phase,
                    "num_random_shifts": self.num_random_shifts,
                },
            )

        lp_sol = solve_prefix_load_lp(preprocessed)
        x_by_id = lp_sol.x_by_id

        small_requests, heavy_requests = self._split_absolute_small_heavy(requests, B)

        small_selected, small_debug = self._run_small_branch(
            requests=small_requests,
            x_by_id=x_by_id,
            B=B,
            rng=rng,
        )

        heavy_selected, heavy_debug = self._run_heavy_branch(
            requests=heavy_requests,
        )

        small_value = sum(r.value for r in small_selected)
        heavy_value = sum(r.value for r in heavy_selected)

        best_selected = small_selected if small_value >= heavy_value else heavy_selected
        chosen_branch = "small" if small_value >= heavy_value else "heavy"

        return self._build_result(
            instance=instance,
            selected_requests=best_selected,
            start_time=start_time,
            extra_meta={
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "lp_objective": lp_sol.objective_value,
                "num_candidates_after_preprocess": len(requests),
                "num_filtered_in_preprocess": instance.n - len(requests),
                "num_absolute_small": len(small_requests),
                "num_absolute_heavy": len(heavy_requests),
                "small_branch_value": small_value,
                "heavy_branch_value": heavy_value,
                "chosen_branch": chosen_branch,
                "rounding_trials_per_phase": self.rounding_trials_per_phase,
                "num_random_shifts": self.num_random_shifts,
                "small_branch_debug": small_debug,
                "heavy_branch_debug": heavy_debug,
            },
        )

    def _split_absolute_small_heavy(
        self,
        requests: List[Request],
        B: float,
    ) -> Tuple[List[Request], List[Request]]:
        small = []
        heavy = []

        for req in requests:
            w = req.combined_workload(B)
            if w <= self.gamma * req.deadline:
                small.append(req)
            else:
                heavy.append(req)

        return small, heavy

    def _run_heavy_branch(
        self,
        requests: List[Request],
    ) -> Tuple[List[Request], Dict]:
        if not requests:
            return [], {
                "num_heavy_requests": 0,
                "num_buckets": 0,
                "best_bucket": None,
                "best_singleton_req_id": None,
            }

        buckets: Dict[int, List[Request]] = defaultdict(list)
        for req in requests:
            ell = math.floor(math.log2(req.deadline)) if req.deadline > 0 else 0
            buckets[ell].append(req)

        best_singleton = None
        best_value = -1.0
        best_bucket = None
        bucket_sizes = {}

        for ell, bucket_requests in buckets.items():
            bucket_sizes[ell] = len(bucket_requests)
            candidate = max(bucket_requests, key=lambda r: (r.value, -r.deadline, -r.req_id))
            if candidate.value > best_value:
                best_value = candidate.value
                best_singleton = candidate
                best_bucket = ell

        if best_singleton is None:
            return [], {
                "num_heavy_requests": len(requests),
                "num_buckets": len(buckets),
                "bucket_sizes": bucket_sizes,
                "best_bucket": None,
                "best_singleton_req_id": None,
            }

        return [best_singleton], {
            "num_heavy_requests": len(requests),
            "num_buckets": len(buckets),
            "bucket_sizes": bucket_sizes,
            "best_bucket": best_bucket,
            "best_singleton_req_id": best_singleton.req_id,
            "best_singleton_value": best_singleton.value,
        }

    def _run_small_branch(
        self,
        requests: List[Request],
        x_by_id: Dict[int, float],
        B: float,
        rng: random.Random,
    ) -> Tuple[List[Request], Dict]:
        if not requests:
            return [], {
                "num_small_requests": 0,
                "num_shifts_attempted": self.num_random_shifts,
                "best_shift_theta": None,
                "best_shift_value": 0.0,
                "num_phases_in_best_shift": 0,
                "best_phase_left_endpoint": None,
                "best_phase_num_good": 0,
                "best_phase_num_small_good": 0,
                "best_phase_lp_value": 0.0,
            }

        best_overall_solution: List[Request] = []
        best_overall_value = 0.0
        best_shift_theta = None
        best_shift_debug = None

        for _ in range(self.num_random_shifts):
            theta = rng.random()
            phases = self._build_shifted_phases(requests, theta)

            best_phase_solution: List[Request] = []
            best_phase_value = 0.0
            best_phase_debug = {
                "best_phase_left_endpoint": None,
                "best_phase_right_endpoint": None,
                "best_phase_num_requests": 0,
                "best_phase_num_good": 0,
                "best_phase_num_small_good": 0,
                "best_phase_lp_value": 0.0,
                "best_phase_selected_ids": [],
            }

            for T, right, phase_requests in phases:
                good_requests = [
                    r for r in phase_requests
                    if r.deadline >= (1.0 + self.alpha) * T
                ]

                small_good_requests = [
                    r for r in good_requests
                    if r.combined_workload(B) <= self.beta * (r.deadline - T)
                ]

                if not small_good_requests:
                    continue

                z_by_id, phase_lp_value = self._solve_phase_lp(
                    requests=small_good_requests,
                    B=B,
                    T=T,
                )

                if not z_by_id:
                    continue

                phase_best = self._round_phase_solution(
                    requests=small_good_requests,
                    z_by_id=z_by_id,
                    B=B,
                    T=T,
                    rng=rng,
                )

                phase_value = sum(r.value for r in phase_best)

                if phase_value > best_phase_value:
                    best_phase_value = phase_value
                    best_phase_solution = phase_best
                    best_phase_debug = {
                        "best_phase_left_endpoint": T,
                        "best_phase_right_endpoint": right,
                        "best_phase_num_requests": len(phase_requests),
                        "best_phase_num_good": len(good_requests),
                        "best_phase_num_small_good": len(small_good_requests),
                        "best_phase_lp_value": phase_lp_value,
                        "best_phase_selected_ids": [r.req_id for r in phase_best],
                    }

            if best_phase_value > best_overall_value:
                best_overall_value = best_phase_value
                best_overall_solution = best_phase_solution
                best_shift_theta = theta
                best_shift_debug = {
                    "num_phases_in_shift": len(phases),
                    **best_phase_debug,
                }

        if best_shift_debug is None:
            best_shift_debug = {
                "num_phases_in_shift": 0,
                "best_phase_left_endpoint": None,
                "best_phase_right_endpoint": None,
                "best_phase_num_requests": 0,
                "best_phase_num_good": 0,
                "best_phase_num_small_good": 0,
                "best_phase_lp_value": 0.0,
                "best_phase_selected_ids": [],
            }

        return best_overall_solution, {
            "num_small_requests": len(requests),
            "num_shifts_attempted": self.num_random_shifts,
            "best_shift_theta": best_shift_theta,
            "best_shift_value": best_overall_value,
            **best_shift_debug,
        }

    def _build_shifted_phases(
        self,
        requests: List[Request],
        theta: float,
    ) -> List[Tuple[float, float, List[Request]]]:
        buckets: Dict[int, List[Request]] = defaultdict(list)

        for req in requests:
            k = math.floor(math.log2(req.deadline) - theta)
            buckets[k].append(req)

        phases = []
        for k in sorted(buckets.keys()):
            T = 2 ** (k + theta)
            right = 2 ** (k + 1 + theta)
            phases.append((T, right, buckets[k]))

        return phases

    def _solve_phase_lp(
        self,
        requests: List[Request],
        B: float,
        T: float,
    ) -> Tuple[Dict[int, float], float]:
        """
        Solve the restricted per-phase LP:

            maximize   sum_i v_i z_i
            s.t.       sum_{i: d_i <= t} w_i z_i <= t - T
                       0 <= z_i <= 1

        where requests are the phase-local small-good requests.
        """
        if not requests:
            return {}, 0.0

        ordered = sort_by_deadline(requests)
        deadlines = sorted(set(r.deadline for r in ordered))
        n = len(ordered)

        A_ub = []
        b_ub = []

        for t in deadlines:
            row = []
            for r in ordered:
                if r.deadline <= t:
                    row.append(r.combined_workload(B))
                else:
                    row.append(0.0)
            A_ub.append(row)
            b_ub.append(t - T)

        c = [-r.value for r in ordered]
        bounds = [(0.0, 1.0) for _ in range(n)]

        result = linprog(
            c=np.array(c, dtype=float),
            A_ub=np.array(A_ub, dtype=float),
            b_ub=np.array(b_ub, dtype=float),
            bounds=bounds,
            method="highs",
        )

        if not result.success:
            return {}, 0.0

        z = result.x.tolist()
        z_by_id = {
            r.req_id: z_i
            for r, z_i in zip(ordered, z)
            if z_i > 1e-12
        }
        phase_lp_value = -result.fun

        return z_by_id, phase_lp_value

    def _round_phase_solution(
        self,
        requests: List[Request],
        z_by_id: Dict[int, float],
        B: float,
        T: float,
        rng: random.Random,
    ) -> List[Request]:
        ordered = sort_by_deadline(requests)

        lam = (1.0 - self.beta) / 4.0
        best_solution: List[Request] = []
        best_value = 0.0

        for _ in range(self.rounding_trials_per_phase):
            sampled = []
            for req in ordered:
                z = z_by_id.get(req.req_id, 0.0)
                q = min(1.0, lam * z)
                if rng.random() <= q:
                    sampled.append(req)

            accepted: List[Request] = []
            prefix_work = 0.0

            for req in sampled:
                w = req.combined_workload(B)
                cap = req.deadline - T

                if prefix_work + w <= cap + 1e-9:
                    accepted.append(req)
                    prefix_work += w

            # global safety guard under the simulator abstraction
            if not is_feasible_schedule(accepted, B):
                repaired = []
                for req in accepted:
                    if is_feasible_schedule(repaired + [req], B):
                        repaired.append(req)
                accepted = repaired

            value = sum(r.value for r in accepted)
            if value > best_value:
                best_value = value
                best_solution = accepted

        return best_solution