"""Validated, immutable input. Actual durations belong to the simulator only."""
from dataclasses import asdict, dataclass
from graphlib import TopologicalSorter
import json
import math


@dataclass(frozen=True)
class ProductionMachine:
    id: str
    capacity: int = 1

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity != 1:
            raise ValueError("production capacity must be one")


@dataclass(frozen=True)
class EdgeDevice:
    id: str
    capacity: int

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("invalid edge capacity")


@dataclass(frozen=True)
class Task:
    id: str
    resource: str
    mean: float
    predecessors: tuple[str, ...] = ()
    cv: float = 0.0
    sample: float | None = None

    @property
    def duration(self):
        return self.mean if self.sample is None else self.sample

    def __post_init__(self):
        object.__setattr__(self, "predecessors", tuple(self.predecessors))
        if not all(math.isfinite(x) and x > 0 for x in (self.mean, self.duration)):
            raise ValueError("duration must be finite and positive")
        if not math.isfinite(self.cv) or self.cv < 0:
            raise ValueError("invalid CV")
        if self.cv == 0 and self.duration != self.mean:
            raise ValueError("deterministic sample differs from its mean")
        if self.cv and self.sample is None:
            raise ValueError("missing realization")


def unique(items):
    ids = {x.id for x in items}
    if len(ids) != len(items) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("nonempty, unique string IDs required")
    return ids


@dataclass(frozen=True)
class Order:
    id: str
    arrival: float
    tasks: tuple[Task, ...]

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if self.arrival < 0 or not math.isfinite(self.arrival):
            raise ValueError("invalid arrival")
        ids = unique(self.tasks)
        for t in self.tasks:
            if not ids.issuperset(t.predecessors) or len(set(t.predecessors)) != len(t.predecessors):
                raise ValueError("unknown or duplicate predecessor")
        TopologicalSorter({t.id: t.predecessors for t in self.tasks}).prepare()


@dataclass(frozen=True)
class Scenario:
    resources: tuple[ProductionMachine | EdgeDevice, ...]
    orders: tuple[Order, ...]

    def __post_init__(self):
        object.__setattr__(self, "resources", tuple(self.resources))
        object.__setattr__(self, "orders", tuple(self.orders))
        unique(self.resources)
        unique(self.orders)
        tasks = [t for o in self.orders for t in o.tasks]
        unique(tasks)
        resources = {r.id: r for r in self.resources}
        for t in tasks:
            if t.resource not in resources:
                raise ValueError("unknown resource")
            if isinstance(resources[t.resource], ProductionMachine) and t.cv:
                raise ValueError("production times must be deterministic")

    def to_json(self):
        data = asdict(self)
        for row, r in zip(data["resources"], self.resources):
            row["type"] = "P" if isinstance(r, ProductionMachine) else "C"
        return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        kinds = {"P": ProductionMachine, "C": EdgeDevice}
        resources = [kinds[r["type"]](r["id"], r["capacity"]) for r in data["resources"]]
        orders = [Order(o["id"], o["arrival"], [Task(**t) for t in o["tasks"]])
                  for o in data["orders"]]
        return cls(resources, orders)
