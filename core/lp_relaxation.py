from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.optimize import linprog

from core.instance import Instance, Request
from core.feasibility import sort_by_deadline


@dataclass
class LPSolution:
    objective_value: float
    x_by_id: Dict[int, float]
    requests_in_order: List[Request]
    x_vector: List[float]


def solve_prefix_load_lp(instance: Instance) -> LPSolution:
    """
    Solve the global prefix-load LP:

        maximize   sum_i v_i x_i
        s.t.       sum_{d_i <= t} p_i^P x_i <= t
                   sum_{d_i <= t} p_i^D x_i <= B t
                   0 <= x_i <= 1

    It is sufficient to consider t among distinct deadlines.
    """
    preprocessed = instance.preprocess()
    requests = sort_by_deadline(preprocessed.requests)
    B = preprocessed.B
    n = len(requests)

    if n == 0:
        return LPSolution(
            objective_value=0.0,
            x_by_id={},
            requests_in_order=[],
            x_vector=[],
        )

    deadlines = sorted(set(r.deadline for r in requests))

    A_ub = []
    b_ub = []

    for t in deadlines:
        row_prefill = []
        row_decode = []

        for r in requests:
            if r.deadline <= t:
                row_prefill.append(r.p_prefill)
                row_decode.append(r.p_decode)
            else:
                row_prefill.append(0.0)
                row_decode.append(0.0)

        A_ub.append(row_prefill)
        b_ub.append(t)

        A_ub.append(row_decode)
        b_ub.append(B * t)

    c = [-r.value for r in requests]  # maximize => minimize negative
    bounds = [(0.0, 1.0) for _ in range(n)]

    result = linprog(
        c=np.array(c, dtype=float),
        A_ub=np.array(A_ub, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"LP solve failed: {result.message}")

    x = result.x.tolist()
    objective_value = -result.fun
    x_by_id = {r.req_id: x_i for r, x_i in zip(requests, x)}

    return LPSolution(
        objective_value=objective_value,
        x_by_id=x_by_id,
        requests_in_order=requests,
        x_vector=x,
    )