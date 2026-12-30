"""A whitelist of frozen values. No private simulator reference or future reports."""
from dataclasses import dataclass
from fractions import Fraction
from .entities import CapacityTrace, ComputeNode, ComputeTask


@dataclass(frozen=True)
class TaskView:
    request_id: str
    arrival_s: float
    deadline_s: float
    task: ComputeTask
    output: bool
    state: str
    remaining_cycles: float
    node_id: str | None
    inputs_ready_in_s: float
    result_version: int
    valid: bool
    delivered: bool
    remaining_exact: Fraction
    attempt_id: int
    start_s: float | None
    finish_s: float | None

    @property
    def key(self):
        return self.request_id, self.task.task_id


@dataclass(frozen=True)
class Feedback:
    time_s: float
    request_id: str
    task_id: str
    kind: str
    valid: bool | None = None
    result_version: int = 0
    reason: str = ""


@dataclass(frozen=True)
class TransferView:
    key: tuple[str, str]
    kind: str
    ends: tuple[str, ...]
    remaining: Fraction
    latency: Fraction


@dataclass(frozen=True)
class Snapshot:
    time_s: float
    nodes: tuple[ComputeNode, ...]
    tasks: tuple[TaskView, ...]
    queues: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    history: tuple[CapacityTrace, ...]
    feedback: tuple[Feedback, ...]
    transfers: tuple[TransferView, ...]
    release_delay: Fraction


@dataclass(frozen=True)
class Assignment:
    request_id: str
    task_id: str
    node_id: str

    @property
    def key(self):
        return self.request_id, self.task_id
