from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Request:
    """
    A single offline request in the OPDS abstraction.

    Attributes
    ----------
    req_id : int
        Unique request id.
    value : float
        Reward obtained if the request finishes by its deadline.
    p_prefill : float
        Prefill workload.
    p_decode : float
        Decode workload.
    deadline : float
        Deadline of the request.
    """
    req_id: int
    value: float
    p_prefill: float
    p_decode: float
    deadline: float

    def combined_workload(self, B: float) -> float:
        """
        Return the combined normalized workload:
            w_i = p_i^P + p_i^D / B
        """
        if B <= 0:
            raise ValueError("B must be positive.")
        return self.p_prefill + self.p_decode / B

    def is_individually_feasible(self, B: float) -> bool:
        """
        Check preprocessing feasibility:
            p_i^P + p_i^D / B <= d_i
        """
        return self.combined_workload(B) <= self.deadline

    def to_dict(self, B: float = None) -> Dict[str, Any]:
        data = {
            "req_id": self.req_id,
            "value": self.value,
            "p_prefill": self.p_prefill,
            "p_decode": self.p_decode,
            "deadline": self.deadline,
        }
        if B is not None:
            data["combined_workload"] = self.combined_workload(B)
            data["individually_feasible"] = self.is_individually_feasible(B)
        return data


@dataclass
class Instance:
    """
    A simulation instance for offline prefill-decode scheduling.

    Attributes
    ----------
    requests : List[Request]
        The request set.
    B : float
        Aggregate decode capacity.
    metadata : Dict[str, Any]
        Optional metadata describing how this instance was generated.
    """
    requests: List[Request]
    B: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.B <= 0:
            raise ValueError("B must be positive.")
        if not self.requests:
            raise ValueError("Instance must contain at least one request.")

    @property
    def n(self) -> int:
        return len(self.requests)

    def feasible_requests(self) -> List[Request]:
        """
        Return requests that survive the preprocessing rule:
            p_i^P + p_i^D / B <= d_i
        """
        return [r for r in self.requests if r.is_individually_feasible(self.B)]

    def infeasible_requests(self) -> List[Request]:
        """
        Return requests removed by preprocessing.
        """
        return [r for r in self.requests if not r.is_individually_feasible(self.B)]

    def preprocess(self) -> "Instance":
        """
        Return a new instance after removing individually infeasible requests.
        """
        return Instance(
            requests=self.feasible_requests(),
            B=self.B,
            metadata={**self.metadata, "preprocessed": True}
        )

    def summary(self) -> Dict[str, Any]:
        """
        Return basic summary statistics for the instance.
        """
        ws = [r.combined_workload(self.B) for r in self.requests]
        values = [r.value for r in self.requests]
        deadlines = [r.deadline for r in self.requests]
        p_prefills = [r.p_prefill for r in self.requests]
        p_decodes = [r.p_decode for r in self.requests]

        return {
            "n": self.n,
            "B": self.B,
            "num_individually_feasible": len(self.feasible_requests()),
            "num_individually_infeasible": len(self.infeasible_requests()),
            "avg_value": sum(values) / len(values),
            "avg_deadline": sum(deadlines) / len(deadlines),
            "avg_prefill": sum(p_prefills) / len(p_prefills),
            "avg_decode": sum(p_decodes) / len(p_decodes),
            "avg_combined_workload": sum(ws) / len(ws),
            "max_deadline": max(deadlines),
            "min_deadline": min(deadlines),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "B": self.B,
            "n": self.n,
            "metadata": self.metadata,
            "requests": [r.to_dict(B=self.B) for r in self.requests],
        }