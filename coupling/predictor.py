"""FIFO continuations over public, immutable observation data only."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from heapq import heappush, heappop
import json
from math import fsum
from pathlib import Path
from time import perf_counter_ns

from environment.events import EPS
from environment.observation import Observation, ResourceView, State, TaskView


def copy_public(obs):
    # All leaves (including predecessor and interval tuples) are immutable values.
    return Observation(obs.time, tuple(TaskView(**vars(t)) for t in obs.tasks),
                       tuple(ResourceView(**vars(r)) for r in obs.resources),
                       tuple(obs.observed_intervals))


@dataclass(frozen=True, slots=True)
class Forecast:
    q: tuple[float, float, float] | None
    g: tuple[float, float, float]
    valid: int


class Predictor:
    def __init__(self, errors="results/predictor-failures"):
        self.errors = Path(errors)
        self.branches = self.elapsed_ns = self.calls = 0

    def predict(self, snapshot, resource, committed_actions=()):
        start = perf_counter_ns()
        obs = copy_public(snapshot)
        try:
            return self._score(obs, resource, tuple(committed_actions))
        except Exception as exc:
            self.errors.mkdir(parents=True, exist_ok=True)
            details = dict(observation=asdict(obs), resource=resource, error=repr(exc),
                           committed=[asdict(a) for a in committed_actions])
            (self.errors/f"{start}.json").write_text(json.dumps(details), encoding="utf8")
            raise
        finally:
            self.elapsed_ns += perf_counter_ns()-start

    def _score(self, obs, resource, committed):
        free = {r.id: r.free for r in obs.resources}
        ready = {t.id: t for t in obs.tasks if t.state == State.READY}
        for a in committed:
            if ready.pop(a.task).resource != a.resource or free[a.resource] <= 0:
                raise ValueError("invalid commitment")
            free[a.resource] -= 1
        if free[resource] == 0:
            return {}
        ids = sorted(k for k, t in ready.items() if t.resource == resource)
        if len(ids) <= free[resource]:
            return {k: Forecast(None, (0., 0., 0.), 0) for k in ids}
        self.calls += 1
        plan = Continuation(obs)
        fixed = tuple(a.task for a in committed)
        # Cache only within this slot. No hash or task ID is reused across snapshots.
        cache = {}
        for k in ids:
            cache[k] = plan.run(fixed + (k,))
            self.branches += 1
        sums = tuple(map(fsum, zip(*cache.values())))
        m = len(ids)
        return {k: Forecast(q, tuple((s-m*x)/(m-1) for s, x in zip(sums, q)), 1)
                for k, q in cache.items()}


class Continuation:
    def __init__(self, obs):
        self.now = obs.time
        self.resources = {r.id: int(r.kind == "C") for r in obs.resources}
        self.free = {r.id: r.free for r in obs.resources}
        self.live = {t.id: t for t in obs.tasks if t.state != State.COMPLETED}
        self.children = defaultdict(list)
        self.indegree = {}
        self.ends = []
        self.ready = {}
        for k, t in self.live.items():
            if t.state == State.RUNNING:
                heappush(self.ends, (obs.time+t.remaining, k))
            elif t.state == State.READY:
                self.ready[k] = t.ready
            else:
                deps = [p for p in t.predecessors if p in self.live]
                self.indegree[k] = len(deps)
                for p in deps:
                    self.children[p].append(k)

    def run(self, forced):
        now, live = self.now, self.live
        free, ready = self.free.copy(), self.ready.copy()
        events, degrees = self.ends.copy(), self.indegree.copy()
        queues = defaultdict(list)
        completed_at = {}
        waits = [0., 0.]
        left = len(live)

        def launch(k):
            t = live[k]
            r = t.resource
            free[r] -= 1
            if free[r] < 0:
                raise ValueError("prediction over capacity")
            waits[self.resources[r]] += now-ready.pop(k)
            heappush(events, (now+t.mean, k))

        for k in forced:
            launch(k)
        for k, when in ready.items():
            heappush(queues[live[k].resource], (when, k))
        while left:
            for r, queue in queues.items():
                while queue and free[r]:
                    launch(heappop(queue)[1])
            if not events:
                raise RuntimeError("prediction deadlock")
            limit = events[0][0]+EPS
            while events and events[0][0] <= limit:
                now, k = heappop(events)
                t = live[k]
                left -= 1
                free[t.resource] += 1
                completed_at[t.order] = now
                for child in self.children.get(k, ()):
                    degrees[child] -= 1
                    if not degrees[child]:
                        ready[child] = now
                        heappush(queues[live[child].resource], (now, child))
        return (*waits, fsum(end-self.now for end in completed_at.values()))


def predict(snapshot, resource, committed_actions=()):
    return Predictor().predict(snapshot, resource, committed_actions)
