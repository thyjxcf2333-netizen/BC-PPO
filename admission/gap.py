"""Finite admission experiments. The online rules see no exogenous continuation."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from time import perf_counter_ns

from .continuation import active, outcome
from .entities import AdmissionDecision, CapacityTrace, check, exact
from .risk import Limits, summarize_pairs
from .simulator import Simulator
from .stage_c import config, offline

LIMIT = Limits(**config()["limits"])
RULES = ("threshold", "eft", "greedy")
ALL = ("candidate_risk", "g", "q0", "q1", "nonpositive_gain")
MASKS = {"C": ALL, "damage": ("g",), "damage_post": ("g", "q1"), "open": ()}
MASKS.update({"drop_"+x: tuple(y for y in ALL if y != x) for x in ALL})


def feasible(row, gate):
    flags = set(row["flags"])
    return not flags.intersection((*MASKS[gate], "budget", "insufficient_K"))


def rules(s, r, delta):
    # Unit threshold for work / (current service rate * candidate time budget).
    work = sum(x.remaining_exact for x in s.tasks) + sum(exact(x.work_cycles) for x in r.tasks)
    budget = sum(n.rate for n in s.nodes)*(exact(r.deadline_s)-exact(s.time_s))
    eft = outcome(s, r, [CapacityTrace(s.time_s, s.nodes)], True)
    return dict(threshold=int(work <= budget), eft=eft[r.request_id], greedy=int(delta > 0))


def evaluate_visible(s, r, paths):
    start = perf_counter_ns()
    old = [j.request_id for j in active(s)]
    # Reuse identical paths without changing the K sample frequencies.
    distinct = {}
    for path in paths:
        if path not in distinct:
            distinct[path] = tuple(outcome(s, r, path, a) for a in (False, True))
    stats = summarize_pairs(r.request_id, old, [distinct[p] for p in paths], LIMIT)
    choices = rules(s, r, stats["delta_u"])
    ms = (perf_counter_ns()-start)/1e6
    return dict(flags=sorted({x.split(":")[0] for x in stats["reasons"]}),
                choices=choices, stats=stats), ms


@dataclass
class Tree:
    rows: dict
    leaves: dict
    n: int


def expand(case, predict, cache, times, max_jobs=6):
    """Replay the unchanged simulator. Branch bits are forced only for enumeration."""
    n = len(case.requests)
    check(1 <= n <= max_jobs, "job budget")
    rows, leaves = {}, {}
    for actions in product("01", repeat=n):
        seen = []

        def force(s, r):
            prefix = "".join(seen)
            k = len(prefix)
            if prefix not in rows:
                key = (k, s, r)
                if key not in cache:
                    t = perf_counter_ns()
                    deadline = max([r.deadline_s]+[x.deadline_s for x in s.tasks])
                    paths = predict(s, deadline, k)
                    prep = (perf_counter_ns()-t)/1e6
                    row, ms = evaluate_visible(s, r, paths)
                    times.append(prep+ms)
                    # Exact tables must not depend on measured machine timing.
                    check(times[-1] <= LIMIT.budget_ms, "budget exceeded: reject, abort exact audit")
                    cache[key] = row
                audit = offline(dict(snapshot=s, candidate=r), case)
                rows[prefix] = dict(**cache[key], harm=len(audit["harmed"]),
                                    exposure=len(active(s)), at=s.time_s,
                                    deadline=r.deadline_s, gain=audit["gain"])
            seen.append(actions[k])
            return AdmissionDecision(r.request_id, s.time_s, actions[k] == "1", "enumerate", "gap")

        sim = Simulator(case).run(force)
        check(len(seen) == n, "decision count")
        leaves["".join(actions)] = sum(v == "delivered" for v in sim.status.values())
    check(len(rows) == 2**n-1 and len(leaves) == 2**n, "incomplete enumeration")
    return Tree(rows, leaves, n)


def follow(tree, gate, method):
    path = ""
    for _ in range(tree.n):
        row = tree.rows[path]
        bit = feasible(row, gate) and row["choices"][method]
        path += str(int(bit))
    return path


def path_metrics(tree, gate, path):
    picked = [tree.rows[path[:j]] for j in range(tree.n)]
    return dict(delivered=tree.leaves[path], accepted=path.count("1"),
                free=sum(feasible(r, gate) for r in picked),
                harmed=sum(r["harm"] for r, a in zip(picked, path) if a == "1"),
                exposed=sum(r["exposure"] for r, a in zip(picked, path) if a == "1"))


def hindsight(tree, gate):
    """Only for bounding an archived trajectory. Knows its future."""
    def visit(path):
        if len(path) == tree.n:
            return tree.leaves[path]
        v = visit(path+"0")
        return max(v, visit(path+"1")) if feasible(tree.rows[path], gate) else v
    return visit("")


def solve(trees, weights, observations, gate):
    """Information-set recursion. No max inside branches still indistinguishable."""
    n = trees[0].n
    check(all(t.n == n for t in trees) and len(weights) == len(trees) == len(observations)
          and sum(weights) == 1 and all(w > 0 for w in weights), "world weights")
    table = {}

    def visit(ids, path):
        k = len(path)
        if k == n:
            return sum(weights[i]*trees[i].leaves[path] for i in ids)/n
        groups = {}
        for i in ids:
            groups.setdefault(observations[i][k], []).append(i)
        total = F()
        for group in groups.values():
            mass = sum(weights[i] for i in group)
            first = trees[group[0]].rows[path]
            check(all(all(trees[i].rows[path][x] == first[x] for x in ("choices","stats","flags"))
                      for i in group), "future leakage")
            q0 = visit(group, path+"0")
            q1 = visit(group, path+"1") if feasible(first, gate) else None
            best = max(q0, q1) if q1 is not None else q0
            for i in group:
                table[i, path] = (q0/mass, None if q1 is None else q1/mass, best/mass)
            total += best
        return total

    value = visit(range(len(trees)), "")
    return value, table


def trace(tree, i, table, gate, method):
    path, loss, mistakes = "", F(), 0
    events = []
    for k in range(tree.n):
        q0, q1, v = table[i, path]
        row = tree.rows[path]
        proposed = row["choices"].get(method, int(q1 is not None and q1 > q0))
        take = int(q1 is not None and proposed)
        regret = v-(q1 if take else q0)
        mistakes += int(regret > 0)
        loss += regret
        events.append(dict(prefix=path, take=take, q0=float(q0),
                           q1=None if q1 is None else float(q1), loss=float(regret)))
        path += str(take)
    return path, loss, mistakes, events
