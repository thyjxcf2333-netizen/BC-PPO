"""Immutable SI-unit inputs, replay format and service records."""
from dataclasses import asdict, dataclass
from fractions import Fraction
from graphlib import TopologicalSorter
import json
from math import isfinite


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x, positive=False):
    check(type(x) in (int, float) and isfinite(x) and (x > 0 if positive else x >= 0),
          "expected finite nonnegative quantity (strictly positive for work and windows)")


def exact(x):
    return Fraction(str(x))


def unique(values, allow_empty=False):
    values = tuple(values)
    check(all(isinstance(v, str) and v for v in values) and len(values) == len(set(values))
          and (values or allow_empty), "expected distinct nonempty IDs")
    return set(values)


@dataclass(frozen=True)
class ComputeNode:
    node_id: str
    role: str
    effective_capacity_cycles_per_s: float
    reserved_capacity_cycles_per_s: float = 0
    reachable: bool = True
    link_bytes_per_s: float = 1
    latency_s: float = 0

    def __post_init__(self):
        unique([self.node_id])
        check(self.role in ("device", "edge", "manager"), "unknown node role")
        check(type(self.reachable) is bool, "invalid reachability")
        for v in (self.effective_capacity_cycles_per_s, self.reserved_capacity_cycles_per_s,
                  self.link_bytes_per_s, self.latency_s):
            number(v)

    @property
    def safe(self):
        if self.role == "manager":
            return Fraction(0)
        return max(Fraction(0), exact(self.effective_capacity_cycles_per_s) -
                   exact(self.reserved_capacity_cycles_per_s))

    @property
    def rate(self):
        return self.safe if self.reachable else Fraction(0)


@dataclass(frozen=True)
class ComputeTask:
    task_id: str
    predecessors: tuple[str, ...]
    work_cycles: float
    compatible_node_ids: tuple[str, ...]
    input_bytes: int = 0
    output_bytes: int = 0
    edge_bytes: tuple[int, ...] = ()  # aligned with predecessors

    def __post_init__(self):
        for field in ("predecessors", "compatible_node_ids", "edge_bytes"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        unique([self.task_id])
        unique(self.predecessors, True)
        unique(self.compatible_node_ids, True)
        number(self.work_cycles, True)
        check(len(self.edge_bytes) == len(self.predecessors), "one byte count per predecessor")
        check(all(type(v) is int and v >= 0 for v in (self.input_bytes, self.output_bytes, *self.edge_bytes)),
              "invalid byte count")


@dataclass(frozen=True)
class ServiceRequest:
    request_id: str
    arrival_s: float
    deadline_s: float
    tasks: tuple[ComputeTask, ...]
    output_ids: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "output_ids", tuple(self.output_ids))
        unique([self.request_id])
        number(self.arrival_s)
        number(self.deadline_s)
        check(self.deadline_s > self.arrival_s, "deadline must follow arrival")
        ids = unique(t.task_id for t in self.tasks)
        graph = {t.task_id: t.predecessors for t in self.tasks}
        parents = {p for values in graph.values() for p in values}
        check(parents <= ids, "unknown predecessor")
        TopologicalSorter(graph).prepare()
        check(unique(self.output_ids) == ids - parents, "outputs must cover all DAG sinks")


@dataclass(frozen=True)
class CapacityTrace:
    time_s: float
    nodes: tuple[ComputeNode, ...]

    def __post_init__(self):
        number(self.time_s)
        object.__setattr__(self, "nodes", tuple(self.nodes))
        unique(n.node_id for n in self.nodes)


@dataclass(frozen=True)
class Instance:
    window_s: float
    requests: tuple[ServiceRequest, ...]
    trace: tuple[CapacityTrace, ...]
    invalid_results: tuple[tuple[str, str], ...] = ()  # offline fault injection only

    def __post_init__(self):
        number(self.window_s, True)
        object.__setattr__(self, "requests", tuple(self.requests))
        object.__setattr__(self, "trace", tuple(self.trace))
        object.__setattr__(self, "invalid_results", tuple(tuple(k) for k in self.invalid_results))
        unique((r.request_id for r in self.requests), True)
        check(self.trace and self.trace[0].time_s == 0 and
              all(a.time_s < b.time_s for a, b in zip(self.trace, self.trace[1:])), "invalid trace times")
        roles = {n.node_id: n.role for n in self.trace[0].nodes}
        for sample in self.trace:
            check({n.node_id: n.role for n in sample.nodes} == roles, "inconsistent node set or role")
        keys = set()
        for r in self.requests:
            check(r.arrival_s < self.window_s, "arrival outside [0,T)")
            for t in r.tasks:
                check(set(t.compatible_node_ids) <= roles.keys(), "unknown node")
                keys.add((r.request_id, t.task_id))
        check(set(self.invalid_results) <= keys, "unknown injected fault")

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        for row in data["requests"]:
            row["tasks"] = tuple(ComputeTask(**t) for t in row["tasks"])
        for row in data["trace"]:
            row["nodes"] = tuple(ComputeNode(**n) for n in row["nodes"])
        data["requests"] = tuple(ServiceRequest(**r) for r in data["requests"])
        data["trace"] = tuple(CapacityTrace(**s) for s in data["trace"])
        return cls(**data)


@dataclass(frozen=True)
class AdmissionDecision:
    request_id: str
    time_s: float
    accepted: bool
    reason: str
    policy_version: str
    prediction_id: str | None = None
    risk_statistics: tuple = ()


@dataclass
class ExecutionRecord:
    request_id: str
    task_id: str
    remaining_cycles: Fraction
    attempt_id: int = 1
    node_id: str | None = None
    state: str = "pending"
    start_s: float | None = None
    finish_s: float | None = None
    result_version: int = 0
    valid: bool = False
    delivered: bool = False


@dataclass(frozen=True)
class ResourceLedger:
    start_s: float
    end_s: float
    kind: str
    node_id: str = ""
    request_id: str = ""
    task_id: str = ""
    capacity_cycles_per_s: float = 0
    allocated_cycles_per_s: float = 0
    cycles: float = 0
    transferred_bytes: float = 0
    latency_used_s: float = 0
    detail: str = ""
