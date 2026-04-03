import random
from typing import Tuple, Optional, Dict, Any, List

from core.instance import Request, Instance


def generate_random_instance(
    n: int,
    B: float,
    seed: Optional[int] = None,
    value_range: Tuple[float, float] = (1.0, 20.0),
    prefill_range: Tuple[float, float] = (1.0, 10.0),
    decode_range: Tuple[float, float] = (1.0, 20.0),
    slack_range: Tuple[float, float] = (1.0, 2.0),
) -> Instance:
    """
    Generate a random offline scheduling instance.

    Parameters
    ----------
    n : int
        Number of requests.
    B : float
        Aggregate decode capacity.
    seed : Optional[int]
        Random seed.
    value_range : (float, float)
        Uniform sampling range for request values.
    prefill_range : (float, float)
        Uniform sampling range for prefill workloads.
    decode_range : (float, float)
        Uniform sampling range for decode workloads.
    slack_range : (float, float)
        Deadline is generated as:
            deadline = combined_workload * slack
        where slack ~ Uniform(slack_range).

    Returns
    -------
    Instance
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if B <= 0:
        raise ValueError("B must be positive.")

    rng = random.Random(seed)
    requests: List[Request] = []

    for i in range(n):
        value = rng.uniform(*value_range)
        p_prefill = rng.uniform(*prefill_range)
        p_decode = rng.uniform(*decode_range)

        combined_workload = p_prefill + p_decode / B
        slack = rng.uniform(*slack_range)
        deadline = combined_workload * slack

        req = Request(
            req_id=i,
            value=value,
            p_prefill=p_prefill,
            p_decode=p_decode,
            deadline=deadline,
        )
        requests.append(req)

    metadata: Dict[str, Any] = {
        "generator": "generate_random_instance",
        "seed": seed,
        "value_range": value_range,
        "prefill_range": prefill_range,
        "decode_range": decode_range,
        "slack_range": slack_range,
    }

    return Instance(
        requests=requests,
        B=B,
        metadata=metadata,
    )