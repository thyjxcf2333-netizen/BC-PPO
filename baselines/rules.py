"""Non-delay online dispatch. No scenario, event queue or offline search access."""
from collections import defaultdict
from graphlib import TopologicalSorter
from math import fsum

from environment.observation import Action, Observation, State


RULES = ("FIFO", "SPT", "MWKR", "CP")


def critical_paths(obs: Observation):
    """Expected work from a task through the longest downstream chain, inclusive."""
    tasks = {t.id: t for t in obs.tasks}
    successors = defaultdict(list)
    for t in tasks.values():
        for p in t.predecessors:
            successors[p].append(t.id)
    order = TopologicalSorter({t.id: t.predecessors for t in tasks.values()}).static_order()
    path = {}
    for key in reversed(tuple(order)):
        path[key] = tasks[key].remaining + max((path[s] for s in successors[key]), default=0.)
    return path


def dispatch(obs: Observation, rule: str) -> tuple[Action, ...]:
    if rule not in RULES:
        raise ValueError(f"unknown dispatch rule {rule}")
    ready, work = defaultdict(list), defaultdict(list)
    for t in obs.tasks:
        if t.state == State.READY:
            ready[t.resource].append(t)
        if rule == "MWKR":
            work[t.order].append(t.remaining)
    totals = {k: fsum(v) for k, v in work.items()}
    path = critical_paths(obs) if rule == "CP" else {}

    def rank(t):
        if rule == "SPT":
            priority = t.mean
        elif rule == "MWKR":
            priority = -totals[t.order]
        elif rule == "CP":
            priority = -path[t.id]
        else:
            priority = 0.
        return priority, t.ready, t.id

    return tuple(Action(r.id, t.id) for r in obs.resources if r.free
                 for t in sorted(ready[r.id], key=rank)[:r.free])
