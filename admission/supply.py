"""Paired synthetic supply and empirical conditional trajectory forecasts for E1."""
from dataclasses import replace
from math import ceil
from statistics import fmean

from numpy.random import SeedSequence, default_rng

from .entities import CapacityTrace, ComputeNode, check

METHODS = ("persistence", "history", "joint")
CALIBRATION, EVALUATION, FORECAST, BOOTSTRAP = range(4)


def rng(cfg, purpose, block, stream=0):
    return default_rng(SeedSequence([cfg["seed"], 101, purpose, block, stream]))


def balanced(generator, n, persistence):
    """A persistent two-state process with a fixed high/low time budget."""
    check(n > 0 and n % 2 == 0 and 0 <= persistence <= 1, "invalid window")
    left = {-1: n//2, 1: n//2}
    sign = 1 if generator.random() < .5 else -1
    values = []
    for i in range(n):
        if i and generator.random() >= persistence:
            sign *= -1
        if not left[sign]:
            sign *= -1
        left[sign] -= 1
        values.append(sign)
    return values


def draw(cfg, regime, purpose, block, epoch):
    # Same D process for all regimes. For E use a common shock or its own path.
    n = cfg["window_steps"]
    a, b = (balanced(rng(cfg, purpose, block, 10*epoch+i), n, cfg["persistence"]) for i in (0, 1))
    if regime == "correlated" and rng(cfg, purpose, block, 10*epoch+2).random() < cfg["common_probability"]:
        b = a
    amplitude = cfg["amplitudes"][regime]
    check(0 <= amplitude <= 1, "unphysical supply amplitude")
    return tuple((1+amplitude*x, 1+amplitude*y) for x, y in zip(a, b))


def report(time, nodes, factors):
    updated = []
    for n in nodes:
        if n.role == "manager":
            updated.append(n)
        else:
            scale = factors[("D", "E").index(n.node_id)]
            f = n.reserved_capacity_cycles_per_s + float(n.safe)*scale
            updated.append(replace(n, effective_capacity_cycles_per_s=round(f, 10)))
    return CapacityTrace(time, updated)


def actual(cfg, spec, block):
    nodes = tuple(ComputeNode(**row) for row in cfg["nodes"])
    nodes = tuple(replace(x, reachable=spec["reachable"]) if x.node_id == "E" else x for x in nodes)
    paths = [draw(cfg, spec["supply"], EVALUATION, block, epoch) for epoch in (0, 1)]
    return tuple(report(i*cfg["step_s"], nodes, pair)
                 for i, pair in enumerate(paths[0]+paths[1]))


def signature(sample):
    return tuple(n.safe for n in sample.nodes if n.role != "manager")


class Forecaster:
    """One model per declared supply regime. No evaluation instance or future input."""
    def __init__(self, cfg, regime):
        self.cfg = cfg
        self.nodes = tuple(ComputeNode(**row) for row in cfg["nodes"])
        self.buckets = {}
        for i in range(cfg["calibration_blocks"]):
            path = draw(cfg, regime, CALIBRATION, i, 1)
            key = signature(report(0, self.nodes, path[0]))
            self.buckets.setdefault(key, []).append(path)

    def predict(self, snapshot, deadline, method, block):
        check(method in METHODS and deadline > snapshot.time_s, "invalid forecast")
        check(snapshot.history and snapshot.history[-1].time_s == snapshot.time_s
              and all(r.time_s <= snapshot.time_s for r in snapshot.history), "observation cutoff")
        step = self.cfg["step_s"]
        length = ceil((deadline-snapshot.time_s)/step)
        check(length <= self.cfg["window_steps"], "outside E1 forecast horizon")
        current = snapshot.history[-1]
        base = tuple(replace(a, reachable=b.reachable, link_bytes_per_s=b.link_bytes_per_s,
                             latency_s=b.latency_s) for a, b in zip(self.nodes, current.nodes, strict=True))
        check([a.node_id for a in base] == [b.node_id for b in current.nodes], "node order")
        if method == "joint":
            pool = self.buckets.get(signature(current), [])
            check(pool, "no conditional calibration support")
            gen = rng(self.cfg, FORECAST, block)
            paths = [pool[int(i)] for i in gen.integers(len(pool), size=self.cfg["samples"])]
        else:
            known = snapshot.history if method == "history" else (current,)
            factors = tuple(fmean(float(signature(r)[j]) for r in known)/float(base[j].safe)
                            for j in range(2))
            paths = [(factors,)*length]
        return tuple((current,) + tuple(report(snapshot.time_s+i*step, base, path[i])
                                       for i in range(1, length)) for path in paths)
