"""Event-driven, non-delay, fixed binding simulation."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .entities import ProductionMachine, Scenario
from .events import Event, EventQueue, Kind
from .generator import generate
from .metrics import summarize
from .observation import Action, Observation, ResourceView, State, TaskView, remaining


@dataclass
class _Record:
    state: State = State.PENDING
    ready: float | None = None
    start: float | None = None
    finish: float | None = None


class DeadlockError(RuntimeError):
    pass


def resource_key(r):
    parts = tuple((0, int(s)) if s.isdigit() else (1, s) for s in re.split(r"(\d+)", r.id))
    return (not isinstance(r, ProductionMachine), parts, r.id)


class SchedulingEnv:
    def __init__(self, max_decisions=None):
        if max_decisions is not None and (type(max_decisions) is not int or max_decisions < 1):
            raise ValueError("max_decisions must be positive")
        self.max_decisions = max_decisions

    def reset(self, seed=42, scenario=None):
        if not isinstance(scenario, Scenario):
            scenario = generate(seed, **(scenario or {}))
        self._resources = {r.id: r for r in sorted(scenario.resources, key=resource_key)}
        self._orders = {o.id: o for o in scenario.orders}
        self._tasks = {t.id: t for o in scenario.orders for t in o.tasks}
        self._owner = {t.id: o.id for o in scenario.orders for t in o.tasks}
        self._events = EventQueue()
        for o in scenario.orders:
            self._events.push(Event(o.arrival, Kind.ORDER_ARRIVAL, o.id))
        self._records = {}
        self._running = defaultdict(set)
        self._ready = defaultdict(set)
        self._arrivals = {}
        self._completed = {}
        self._active = set()
        self._trace = []
        self._time = self._reward = 0.
        self._steps = 0
        self._status = "running"
        self._pre_cost = self._advance()
        return self.get_observation()

    def _kind(self, rid):
        return "P" if isinstance(self._resources[rid], ProductionMachine) else "C"

    def _free(self, rid):
        return self._resources[rid].capacity - len(self._running[rid])

    def _apply(self, event):
        key = event.key
        if event.kind == Kind.ORDER_ARRIVAL:
            self._active.add(key)
            self._arrivals[key] = event.time
            self._records.update({t.id: _Record() for t in self._orders[key].tasks})
            return
        record = self._records[key]
        record.state, record.finish = State.COMPLETED, event.time
        self._running[self._tasks[key].resource].remove(key)
        oid = self._owner[key]
        if all(self._records[t.id].finish is not None for t in self._orders[oid].tasks):
            self._completed[oid] = event.time
            self._active.remove(oid)

    def _advance(self):
        cost = 0.
        while len(self._completed) < len(self._orders):
            if not self._events:
                self._status = "deadlock"
                raise DeadlockError("unfinished orders without a future event")
            # Integrate at exact event times, dispatch only after the complete batch.
            for e in self._events.pop_batch():
                cost += len(self._active) * (e.time - self._time)
                self._time = e.time
                self._apply(e)
            for oid in sorted(self._active):
                for t in self._orders[oid].tasks:
                    rec = self._records[t.id]
                    if rec.state != State.PENDING:
                        continue
                    ends = [self._records[p].finish for p in t.predecessors]
                    if None not in ends:
                        rec.ready = max([self._arrivals[oid]] + ends)
                        rec.state = State.READY
                        self._ready[t.resource].add(t.id)
            if any(self._free(r) and self._ready[r] for r in self._resources):
                return cost
        self._status = "terminated"
        return cost

    def get_feasible_actions(self):
        return {r: tuple(Action(r, k) for k in sorted(self._ready[r]))
                for r in self._resources if self._free(r) and self._ready[r]}

    def step(self, joint_action):
        if self._status != "running":
            raise RuntimeError("reset required")
        actions = tuple(joint_action)
        feasible = self.get_feasible_actions()
        required = sum(min(self._free(r), len(opts)) for r, opts in feasible.items())
        if len(actions) != required:
            raise ValueError("non-delay dispatch must fill all feasible slots")
        seen = set()
        counts = defaultdict(int)
        for a in actions:
            if not isinstance(a, Action) or a not in feasible.get(a.resource, ()) or a.task in seen:
                raise ValueError("illegal or duplicate action")
            seen.add(a.task)
            counts[a.resource] += 1
            if counts[a.resource] > self._free(a.resource):
                raise ValueError("capacity exceeded")

        # All validation precedes the first mutation. The joint action has one timestamp.
        rank = {r: i for i, r in enumerate(self._resources)}
        for a in sorted(actions, key=lambda a: (rank[a.resource], a.task)):
            rid, k = a.resource, a.task
            rec = self._records[k]
            self._ready[rid].remove(k)
            self._running[rid].add(k)
            rec.state, rec.start = State.RUNNING, self._time
            kind = Kind.PRODUCTION_COMPLETE if self._kind(rid) == "P" else Kind.COMPUTING_COMPLETE
            self._events.push(Event(self._time+self._tasks[k].duration, kind, k))
            self._trace.append(k)

        self._steps += 1
        reward = -self._advance()
        self._reward += reward
        if self._status == "running" and self._steps == self.max_decisions:
            self._status = "truncated"
        return (self.get_observation(), reward, self._status == "terminated",
                self._status == "truncated", {"pre_decision_cost": self._pre_cost})

    def _remaining(self, k):
        t, rec = self._tasks[k], self._records[k]
        if rec.finish is not None:
            return 0.
        if rec.start is None:
            return t.mean
        return remaining(t.mean, t.cv, self._time - rec.start)

    def get_observation(self):
        tasks = []
        for oid in sorted(self._active):
            for t in sorted(self._orders[oid].tasks, key=lambda x: x.id):
                rec = self._records[t.id]
                tasks.append(TaskView(t.id, oid, self._arrivals[oid], t.resource, t.predecessors,
                                      t.mean, t.cv, rec.state, rec.ready, rec.start, rec.finish,
                                      self._remaining(t.id)))
        resources = tuple(ResourceView(r, self._kind(r), obj.capacity, self._free(r),
                                       tuple(self._remaining(k) for k in sorted(self._running[r])),
                                       len(self._ready[r]),
                                       sum(self._tasks[k].mean for k in sorted(self._ready[r])))
                          for r, obj in self._resources.items())
        times = list(self._arrivals.values())
        return Observation(self._time, tuple(tasks), resources,
                           tuple(b-a for a, b in zip(times, times[1:])))

    def export_schedule(self, path=None):
        rows = []
        for k in self._trace:
            rec, task, oid = self._records[k], self._tasks[k], self._owner[k]
            rows.append(dict(task=k, order=oid, arrival=self._arrivals[oid], resource=task.resource,
                             kind=self._kind(task.resource), predecessors=list(task.predecessors),
                             ready=rec.ready, start=rec.start, finish=rec.finish, mean=task.mean))
        if path is not None:
            Path(path).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        return rows

    def get_metrics(self):
        return summarize(self.export_schedule(), self.get_observation().resources,
                         self._completed, self._arrivals, self._reward, self._pre_cost, self._status)
