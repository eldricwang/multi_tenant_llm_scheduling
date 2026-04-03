from dataclasses import dataclass, field
from typing import List, Dict, Any
from abc import ABC, abstractmethod
import time

from core.instance import Instance, Request


@dataclass
class AlgorithmResult:
    """
    Standard output format for all scheduling algorithms.
    """
    algorithm_name: str
    selected_requests: List[Request]
    total_value: float
    runtime_sec: float
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_completed(self) -> int:
        return len(self.selected_requests)

    @property
    def completion_rate(self) -> float:
        total_requests = self.meta.get("total_requests", None)
        if total_requests is None or total_requests == 0:
            return 0.0
        return self.num_completed / total_requests

    def selected_request_ids(self) -> List[int]:
        return [r.req_id for r in self.selected_requests]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm_name": self.algorithm_name,
            "selected_request_ids": self.selected_request_ids(),
            "num_completed": self.num_completed,
            "total_value": self.total_value,
            "runtime_sec": self.runtime_sec,
            "meta": self.meta,
        }


class BaseScheduler(ABC):
    """
    Abstract base class for all schedulers.
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def solve(self, instance: Instance) -> AlgorithmResult:
        """
        Run the scheduling algorithm on the given instance.
        """
        pass

    def _build_result(
        self,
        instance: Instance,
        selected_requests: List[Request],
        start_time: float,
        extra_meta: Dict[str, Any] = None,
    ) -> AlgorithmResult:
        """
        Helper function to construct an AlgorithmResult object.
        """
        runtime_sec = time.time() - start_time
        total_value = sum(r.value for r in selected_requests)

        meta = {
            "total_requests": instance.n,
            "B": instance.B,
        }
        if extra_meta:
            meta.update(extra_meta)

        return AlgorithmResult(
            algorithm_name=self.name,
            selected_requests=selected_requests,
            total_value=total_value,
            runtime_sec=runtime_sec,
            meta=meta,
        )