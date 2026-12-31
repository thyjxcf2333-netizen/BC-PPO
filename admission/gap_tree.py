"""A known finite law for a short burst of computation requests. No training."""
import argparse
import json
import lzma
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from .e1 import read_config, write
from .e1_cases import GRAPHS
from .entities import CapacityTrace, ComputeNode, ComputeTask, Instance, ServiceRequest, check
from .gap import expand, path_metrics, solve, trace, MASKS, RULES, LIMIT
from .supply import report

CFG = yaml.safe_load(Path("configs/admission/gap.yaml").read_text())
NODES = tuple(ComputeNode(**r) for r in read_config()["nodes"])
DIMS = ("burst_spacing", "supply_amplitude", "initial_work", "later_work", "urgent_slack")


def cells():
    for i, values in enumerate(product(*(CFG[k] for k in DIMS))):
        yield dict(cell=i, **dict(zip(DIMS, values)))


def request(j, at, work, slack):
    graph = list(GRAPHS.values())[j % 3]
    tasks = [ComputeTask(str(k), tuple(map(str, pred)), work*[2,3,5,6][k]/16,
                         ("D","E"), int(k == 0), 2 if k == 3 else 0, (2,)*len(pred))
             for k, pred in enumerate(graph)]
    return ServiceRequest(f"R{j:02d}", at, at+slack, tasks, ("3",))


def changes(time, sign, amp):
    return report(time, NODES, (1+sign*amp, 1+sign*amp))


def instance(c, urgent, early, late):
    a = c["supply_amplitude"]
    events = (CapacityTrace(0, NODES), changes(1, early, a), changes(3, late, a))
    jobs = [request(0, 0, c["initial_work"], 2+c["initial_work"]/4)]
    for j in range(3):
        at = 1+j*c["burst_spacing"]
        jobs.append(request(j+1, at, c["later_work"], c["urgent_slack"] if urgent else 10))
    return Instance(at+1, jobs, events)


def forecast(c, s, deadline, k):
    # Future shock signs are independent. Use a separate stream for model sampling.
    rng = np.random.default_rng([CFG["seed"], CFG["namespace"], c["cell"], k])
    draws = rng.choice([-1,1], size=(LIMIT.samples,2))
    return tuple((CapacityTrace(s.time_s, s.nodes),)+tuple(
        changes(t, int(sign), c["supply_amplitude"]) for t, sign in zip((1,3), signs)
        if s.time_s < t < deadline) for signs in draws)


def visible(case, signal):
    # The solver partitions by public exogenous prefixes. Its recursion retains
    # previous partitions and actions, which determine all endogenous feedback.
    return [(signal, job, tuple(x for x in case.trace if x.time_s <= job.arrival_s))
            for job in case.requests]


def worlds(c):
    times, cache = [], {}
    base = []
    signs = [-1,1] if c["supply_amplitude"] else [1]
    check(4*len(signs)**2 <= CFG["max_worlds"], "world budget")
    for urgent, x, y in product((0,1), signs, signs):
        case = instance(c, urgent, x, y)
        tree = expand(case, lambda s,d,k: forecast(c,s,d,k), cache, times, CFG["max_jobs"])
        base.append((urgent, case, tree))
    return base, times


def evaluate(c):
    base, times = worlds(c)
    # Pre-window history: observed quiet/busy signal only, equiprobable.
    copies = [(sig, u, case, t) for sig in (0,1) for u,case,t in base]
    trees = [t for _,_,_,t in copies]
    obs = [visible(case, sig) for sig,_,case,_ in copies]
    blind = [visible(case, None) for _,_,case,_ in copies]
    result, events, nodes = [], [], []
    for accuracy in CFG["signals"]:
        p = F(str(accuracy))
        weights = [(p if sig == urgent else 1-p)/len(base) for sig,urgent,_,_ in copies]
        for gate in MASKS:
            v, table = solve(trees, weights, obs, gate)
            b, _ = solve(trees, weights, blind, gate)
            check(v >= b and (p != F(1,2) or b == v), "information ordering")
            key = dict(**c, accuracy=accuracy, gate=gate)
            for method in (*RULES, "optimal"):
                records = []
                for i, (_, _, case, tree) in enumerate(copies):
                    path, loss, mistakes, log = trace(tree, i, table, gate, method)
                    if gate in ("damage","C","damage_post"):
                        events.append([accuracy,gate,method,i,path,log])
                    records.append(dict(**path_metrics(tree, gate, path), mistakes=mistakes,
                                        loss=loss, missed=sum(x["take"]==0 and x["loss"]>0 for x in log)))
                def avg(field):
                    return sum(w*r[field] for w,r in zip(weights, records))
                value = avg("delivered")/tree.n
                check(v-value == avg("loss"), "regret telescope")
                check(value == v if method == "optimal" else value <= b, "policy bound")
                result.append(dict(**key, method=method, rate=float(value), online=float(v),
                                   blind=float(b), history=float(v-b), loss=float(avg("loss")),
                                   **{field:float(avg(field)) for field in
                                      ("accepted","free","harmed","exposed","mistakes","missed")}))
            for (i, prefix), (q0,q1,best) in table.items():
                nodes.append([accuracy,gate,i,prefix,str(q0),str(q1),str(best)])
    raw = dict(**c, base=[dict(urgent=u, case=json.loads(case.to_json()),
                sha256=sha256(case.to_json().encode()).hexdigest(), rows=t.rows, leaves=t.leaves)
                for u,case,t in base], nodes=nodes, events=events)
    return result, raw, times


def main(out, workers):
    out.mkdir(parents=True)
    rows, times = [], []
    with ProcessPoolExecutor(workers) as pool, lzma.open(out/"tree.jsonl.xz","wt",preset=3) as f:
        for i,(items,raw,ms) in enumerate(pool.map(evaluate, cells())):
            rows.extend(items)
            times.extend(ms)
            print(json.dumps(raw,separators=(",", ":")), file=f)
            if (i+1)%12 == 0:
                print(i+1, "complete", flush=True)
    write(out/"tree.csv", rows)
    print("cells", i+1, "rows", len(rows), "unique computations", len(times), "max ms", max(times))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    main(a.out, a.workers)
