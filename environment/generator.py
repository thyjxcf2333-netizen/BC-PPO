"""Frozen synthetic templates and exogenous streams (specification 02)."""
from collections import Counter
from math import isfinite, log1p, sqrt
from numpy.random import SeedSequence, default_rng

from .entities import EdgeDevice, Order, ProductionMachine, Scenario, Task


def s00():
    rows = zip("ABC", [(2, 6, 2), (3, 2, 8), (2, 3, 5)])
    orders = [Order(i, 0, (Task(i+"P1", "M1", a), Task(i+"C1", "E1", b, (i+"P1",)),
                           Task(i+"P2", "M2", c, (i+"C1",)))) for i, (a, b, c) in rows]
    return Scenario((ProductionMachine("M1"), ProductionMachine("M2"), EdgeDevice("E1", 1)), orders)


def template(k, topology):
    if topology == "branch":
        return {"P1": (), "C1": ("P1",), "C2": ("P1",), "P2": ("C1",),
                "P3": ("C2",), "C3": ("P2", "P3"), "P4": ("C3",)}
    if topology != "serial":
        raise ValueError("unknown topology")
    names = [x for j in range(1, k+1) for x in (f"P{j}", f"C{j}")][:-1]
    return {n: (names[j-1],) if j else () for j, n in enumerate(names)}


def binding(name, machines, devices):
    prefix, size = ("M", machines) if name[0] == "P" else ("E", devices)
    return prefix + str(1 + (int(name[1:])-1) % size)


def arrival_rate(rho=.8, machines=4, devices=2, capacity=2, topology="serial"):
    load = Counter()
    for k in (3, 4, 5):
        for name in template(k, topology):
            load[binding(name, machines, devices)] += 6 if name[0] == "P" else 3.5 / capacity
    return rho / (max(load.values()) / 3)


def arrival_times(rng, count, rate, mode, times=None, interval=None):
    if mode == "specified":
        if times is None or len(times) != count or list(times) != sorted(times):
            raise ValueError("expected a nondecreasing arrival list")
        return times
    if mode not in ("fixed", "exponential", "piecewise"):
        raise ValueError("unknown arrival mode")
    result = [0.0]
    for i in range(1, count):
        if mode == "fixed":
            gap = 1/rate if interval is None else interval
        else:
            factor = (.5 if i+1 <= count//2 else 1.5) if mode == "piecewise" else 1
            gap = rng.exponential(1/(rate*factor))
        if gap < 0 or not isfinite(gap):
            raise ValueError("invalid interval")
        result.append(result[-1] + gap)
    return result


def generate(seed=42, *, name="S01", condition=101, instance=0, orders=30,
             machines=4, devices=2, capacity=2, cv=.2, rho=.8, topology="serial",
             arrival="exponential", times=None, interval=None, stage=1, purpose=1):
    if name == "S00":
        return s00()
    if name != "S01" or stage not in (1, 2) or purpose not in (1, 2, 3):
        raise ValueError("invalid scenario or seed namespace")
    if any(type(n) is not int or n < 1 for n in (machines, devices, capacity, orders)):
        raise ValueError("invalid size")
    if not (isfinite(cv) and cv >= 0 and isfinite(rho) and rho > 0):
        raise ValueError("invalid variability or load")
    root = seed if purpose == 1 else {(1, 2): 9101, (1, 3): 9102,
                                      (2, 2): 9001, (2, 3): 9002}[stage, purpose]

    def stream(code, *task_id):
        return default_rng(SeedSequence([root, stage, purpose, condition, instance, code],
                                        spawn_key=task_id))

    rate = arrival_rate(rho, machines, devices, capacity, topology)
    arrivals = arrival_times(stream(1), orders, rate, arrival, times, interval)
    resources = [ProductionMachine(f"M{i+1}") for i in range(machines)]
    resources.extend(EdgeDevice(f"E{i+1}", capacity) for i in range(devices))
    design = stream(2)
    variance = log1p(cv**2)
    batch = []
    for i, release in enumerate(arrivals, 1):
        oid = f"O{i:06d}"
        k = 4 if topology == "branch" else int(design.integers(3, 6))
        tasks = []
        for n, preds in template(k, topology).items():
            is_compute = n.startswith("C")
            mean = int(design.integers(1, 7) if is_compute else design.integers(2, 11))
            sample = None
            if is_compute and cv:
                sample = mean * stream(3, i, int(n[1:])).lognormal(-variance/2, sqrt(variance))
            tasks.append(Task(oid+n, binding(n, machines, devices), mean,
                              tuple(oid+p for p in preds), cv if is_compute else 0, sample))
        batch.append(Order(oid, release, tasks))
    return Scenario(resources, batch)
