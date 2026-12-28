"""V2 synthetic instances. No model identifier is used for exogenous streams."""
from collections import Counter
from hashlib import sha256
from math import isfinite, log1p, sqrt
from pathlib import Path
import yaml
from numpy.random import SeedSequence, default_rng

from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from environment.generator import binding, template

TOPOLOGIES = ("serial", "branch", "join")
GRAPHS = {key: template(4, key) for key in TOPOLOGIES[:2]}
GRAPHS["join"] = {"P1": (), "C1": ("P1",), "C2": ("P1",), "P2": ("C1", "C2"),
                  "C3": ("P2",), "P3": ("C3",), "P4": ("P3",)}
PURPOSES = {"train": (42, 1), "validation": (9101, 2), "diagnostic": (9401, 3)}


def config(path="configs/stage2.yaml"):
    data = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    if data["seed"] != 42 or data["diagnostic_root"] != PURPOSES["diagnostic"][0]:
        raise ValueError("expected seed 42 and diagnostic root 9401")
    return data


def rate(topology, machines=4, devices=2, capacity=2, multiplier=2.5, rho=.8, **_):
    load = Counter()
    for node in GRAPHS[topology]:
        load[binding(node, machines, devices)] += (6 if node[0] == "P" else 3.5*multiplier/capacity)
    return rho/max(load.values())


def stream(purpose, condition, instance, code, *key):
    root, pid = PURPOSES[purpose]
    return default_rng(SeedSequence([root, pid, condition, instance, code], spawn_key=key))


def generate(instance, purpose="train", topology=None, *, orders=30, machines=4, devices=2,
             capacity=2, multiplier=2.5, rho=.8, cv=.2, condition=0):
    if any(type(n) is not int or n < 1 for n in (orders, machines, devices, capacity)):
        raise ValueError("invalid size")
    if not all(map(isfinite, (multiplier, rho, cv))) or min(multiplier, rho) <= 0 or cv < 0:
        raise ValueError("invalid workload")
    if purpose not in PURPOSES:
        raise ValueError("formal data disabled")
    if topology is not None:
        instance = instance*3 + TOPOLOGIES.index(topology)

    def rng(code, *key):
        return stream(purpose, condition, instance, code, *key)

    if topology is None:
        topology = TOPOLOGIES[int(rng(2).integers(3))]
    lam = rate(topology, machines, devices, capacity, multiplier, rho)
    gaps = rng(1).exponential(1/lam, orders-1)
    design = rng(3)
    resources = [ProductionMachine(f"M{i+1}") for i in range(machines)]
    resources.extend(EdgeDevice(f"E{i+1}", capacity) for i in range(devices))
    nodes = [(n, binding(n, machines, devices), pred) for n, pred in GRAPHS[topology].items()]
    prod = design.integers(2, 11, (orders, 4))
    comp = design.integers(1, 7, (orders, 3))*multiplier
    v = log1p(cv**2)
    jobs, release = [], 0.
    for i in range(orders):
        if i:
            release += float(gaps[i-1])
        oid = f"O{i+1:06d}"
        tasks = []
        for name, rid, pred in nodes:
            j = int(name[1:])
            compute = name.startswith("C")
            mean = float((comp if compute else prod)[i, j-1])
            sample = mean*rng(4, i+1, j).lognormal(-v/2, sqrt(v)) if compute and cv else None
            tasks.append(Task(oid+name, rid, mean, tuple(oid+p for p in pred),
                              cv if compute else 0., sample))
        jobs.append(Order(oid, release, tasks))
    return topology, Scenario(resources, jobs)


def digest(scenario):
    return sha256(scenario.to_json().encode()).hexdigest()
