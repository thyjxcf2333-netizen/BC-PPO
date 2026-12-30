"""Rolling forecasts conditioned on observed reports only, including off-grid arrivals."""
from functools import lru_cache
from math import ceil

from numpy.random import default_rng

from .entities import CapacityTrace, ComputeNode, Instance, ServiceRequest, ComputeTask, check
from .e1_cases import GRAPHS
from .e1 import read_config
from .supply import report, draw, signature

CAL, TRUTH, PRED, WORK, ARRIVAL, BOOT = range(6)


def stream(purpose, block, index=0):
    return default_rng([42, 102, purpose, block, index])


def window(cfg, regime, purpose, block, epoch):
    # Distinct purpose IDs from B (0..3); only the plant sees purpose 11.
    return draw(cfg, regime, 10+purpose, block, epoch)


def generate(cfg, regime, load, block):
    base = read_config()
    period = 16/(8*load)
    count = cfg["jobs"]
    arrivals = stream(ARRIVAL, block)
    jobs = []
    for i in range(count):
        at = round((i+.5+arrivals.uniform(-1, 1)*cfg["jitter_fraction"])*period, 5)
        deadline = round(at+cfg["slack_s"][i % len(cfg["slack_s"])], 5)
        amounts = stream(WORK, block, i).permutation([2, 3, 5, 6])
        graph = list(GRAPHS.values())[i % len(GRAPHS)]
        tasks = [ComputeTask(str(j), tuple(map(str, pred)), int(amounts[j]), ("D", "E"),
                             int(j == 0), 2 if j == 3 else 0, (2,)*len(pred))
                 for j, pred in enumerate(graph)]
        jobs.append(ServiceRequest(f"R{i:02d}", at, deadline, tasks, ("3",)))
    end = count*period
    nodes = tuple(ComputeNode(**n) for n in base["nodes"])
    n = base["window_steps"]
    trace = []
    for epoch in range(ceil(max(end, max(r.deadline_s for r in jobs))/n)):
        for j, f in enumerate(window(base, regime, TRUTH, block, epoch)):
            trace.append(report(epoch*n+j, nodes, f))
    return Instance(end, jobs, trace)


class Rolling:
    def __init__(self, regime):
        base = read_config()
        self.n = base["window_steps"]
        nodes = tuple(ComputeNode(**n) for n in base["nodes"])
        self.bank = tuple(tuple(report(j, nodes, f) for j, f in enumerate(
            window(base, regime, CAL, i, 0))) for i in range(base["calibration_blocks"]))
        self.keys = tuple(tuple(map(signature, path)) for path in self.bank)

    def predict(self, snap, deadline, block, index, k):
        now = snap.time_s
        tick = int(now)
        check(0 <= now < deadline and len(snap.history) == tick+1 and
              all(r.time_s == i for i, r in enumerate(snap.history)), "report cutoff")
        offset = tick % self.n
        prefix = tuple(map(signature, snap.history[tick-offset:]))
        # Back off to the longest supported suffix at the same phase.
        for skip in range(len(prefix)):
            pool = [i for i, path in enumerate(self.keys) if path[skip:offset+1] == prefix[skip:]]
            if pool:
                break
        check(pool, "unsupported current supply")
        gen = stream(PRED, block, index)
        paths = []
        for _ in range(k):
            sample = self.bank[int(gen.choice(pool))]
            path = [CapacityTrace(now, snap.nodes)]
            for t in range(tick+1, ceil(deadline)):
                if t % self.n == 0:
                    sample = self.bank[int(gen.integers(len(self.bank)))]
                path.append(CapacityTrace(t, sample[t % self.n].nodes))
            paths.append(tuple(path))
        return tuple(paths), dict(pool=len(pool), skipped=skip, observed=len(prefix))


@lru_cache(maxsize=4)
def model(regime):
    return Rolling(regime)
