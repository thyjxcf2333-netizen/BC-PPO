"""Matched exogenous draws for the six frozen scene variants."""
from collections import Counter
from math import log1p, sqrt
from pathlib import Path

import yaml
from numpy.random import SeedSequence, default_rng

from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from experiments.scenarios import GRAPHS, TOPOLOGIES

IDS = ("S1", "S1a", "S2", "S3", "S4", "S5")
RESOURCES = ("M1", "M2", "M3", "M4", "E1", "E2")


def config():
    cfg = yaml.safe_load(Path("configs/v2/scenes.yaml").read_text(encoding="utf8"))
    if cfg["root"] != 9402 or cfg["instances"] != 30 or tuple(cfg["scenes"]) != IDS:
        raise ValueError("expected the six diagnostic scenarios and root 9402")
    if (cfg["high_duration"]*cfg["high_factor"] +
            (cfg["period"]-cfg["high_duration"])*cfg["low_factor"] != cfg["period"]):
        raise ValueError("periodic intensity does not preserve mean rate")
    return cfg


def resource(node, order_index, alternate):
    if node.startswith("P"):
        return "M" + node[1:]
    swap = order_index % 2 if alternate else 0
    return "E" + str(1 + (int(node[1:])-1 + swap) % 2)


def calibration(spec):
    # Average over an odd/even pair, then divide by parallel capacity.
    work = Counter()
    for i in (0, 1):
        for node in GRAPHS["serial"]:
            rid = resource(node, i, spec["alternate"])
            work[rid] += (6 if rid[0] == "M" else 3.5*spec["multiplier"]/2) / 2
    lam = spec["rho"] / max(work.values())
    return dict(rate=lam, work_per_slot=dict(work),
                nominal_load={k: lam*v for k, v in work.items()})


def inverse_clock(u, cfg):
    """Invert integrated rate divided by mean rate, including whole cycles."""
    period = cfg["period"]
    k, z = divmod(u, period)
    peak = cfg["high_duration"]
    high = cfg["high_factor"]
    if z <= peak * high:
        return period*k + z/high
    return period*k + peak + (z-peak*high)/cfg["low_factor"]


def generate(cfg, name, index):
    if cfg["root"] != 9402 or not 0 <= index < cfg["instances"]:
        raise ValueError("invalid diagnostic stream")
    spec = cfg["scenes"][name]
    n = spec["orders"]
    lam = calibration(spec)["rate"]

    def stream(code, *task):
        seed = SeedSequence([9402, 3, 0, index, code], spawn_key=task)
        return default_rng(seed)

    # Use blocks so S1a starts with exactly the same 30 orders as S1.
    design = stream(3)
    means = []
    for _ in range(0, n, 30):
        prod = design.integers(2, 11, (30, 4))
        comp = design.integers(1, 7, (30, 3))
        means.extend(zip(prod, comp))
    gaps = stream(1).exponential(1/lam, n-1)
    topology_rng = stream(2)
    variance = log1p(spec["cv"]**2)
    clock = 0.
    jobs, templates = [], []
    for i, (p, c) in enumerate(means[:n]):
        if i:
            clock += float(gaps[i-1])
        arrival = inverse_clock(clock, cfg) if spec["burst"] else clock
        t = TOPOLOGIES[int(topology_rng.integers(3)) if spec["mixed"] else index % 3]
        templates.append(t)
        oid = f"O{i+1:06d}"
        tasks = []
        for node, pred in GRAPHS[t].items():
            j = int(node[1:])
            compute = node[0] == "C"
            rid = resource(node, i, spec["alternate"])
            mean = float(c[j-1]*spec["multiplier"] if compute else p[j-1])
            sample = mean*stream(4, i+1, j).lognormal(-variance/2, sqrt(variance)) if compute else None
            tasks.append(Task(oid+node, rid, mean, tuple(oid+k for k in pred),
                              spec["cv"] if compute else 0., sample))
        jobs.append(Order(oid, arrival, tasks))
    resources = [ProductionMachine(k) for k in RESOURCES[:4]] + [EdgeDevice(k, 2) for k in RESOURCES[4:]]
    return Scenario(resources, jobs), templates
