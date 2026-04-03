from typing import List

from core.instance import Request


def sort_by_deadline(requests: List[Request]) -> List[Request]:
    """
    Return requests sorted by nondecreasing deadline.
    Tie-break by req_id for deterministic behavior.
    """
    return sorted(requests, key=lambda r: (r.deadline, r.req_id))


def cumulative_workloads_in_edf_order(requests: List[Request], B: float) -> List[float]:
    """
    Sort requests by EDF and return prefix sums of combined workload.
    """
    ordered = sort_by_deadline(requests)
    cumulative = []
    total = 0.0

    for req in ordered:
        total += req.combined_workload(B)
        cumulative.append(total)

    return cumulative


def is_feasible_schedule(requests: List[Request], B: float) -> bool:
    """
    Check feasibility under EDF:
    after sorting by deadlines, every prefix cumulative workload
    must not exceed the corresponding deadline.
    """
    ordered = sort_by_deadline(requests)
    total = 0.0

    for req in ordered:
        total += req.combined_workload(B)
        if total > req.deadline:
            return False

    return True


def can_append_request(selected: List[Request], candidate: Request, B: float) -> bool:
    """
    Check whether adding candidate to selected preserves feasibility.
    """
    return is_feasible_schedule(selected + [candidate], B)