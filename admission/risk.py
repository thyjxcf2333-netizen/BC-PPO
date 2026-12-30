"""Stage C. Paired scenario estimates, simultaneous one-sided binomial bounds."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, ceil, log, log1p
from time import perf_counter_ns

from .continuation import active, outcome
from .entities import AdmissionDecision, check
from .feasibility import inspect_path


@dataclass(frozen=True)
class Limits:
    samples: int
    alpha: float
    new: float
    damage: float
    warning: float
    budget_ms: float

    def __post_init__(self):
        check(self.samples > 0 and self.budget_ms > 0 and
              all(0 < x < 1 for x in (self.alpha, self.new, self.damage, self.warning)), "limits")

    def minimum_k(self, incumbents):
        # Three constraints per incumbent (g, q0 and q1), plus candidate failure.
        threshold = min(self.new, self.damage, self.warning) if incumbents else self.new
        return ceil(log(self.alpha/(1+3*incumbents))/log1p(-threshold))


@lru_cache(maxsize=4096)
def upper(failures, k, tail):
    """One-sided Clopper-Pearson applied only to draws from the prediction model."""
    check(0 <= failures <= k and k > 0 and 0 < tail < 1, "binomial input")
    if failures == k:
        return 1.
    lo, hi = 0., 1.
    for _ in range(55):
        p = (lo+hi)/2
        cdf = sum(comb(k, j)*p**j*(1-p)**(k-j) for j in range(failures+1))
        if cdf > tail:
            lo = p
        else:
            hi = p
    return hi


def summarize_pairs(candidate, old, pairs, limits):
    k = len(pairs)
    check(k == limits.samples and candidate not in old and len(set(old)) == len(old), "pair count")
    m = 1+3*len(old)
    ids = set(old) | {candidate}
    for a, b in pairs:
        check(set(a) == set(b) == ids and a[candidate] == 0 and
              all(x in (0, 1) for x in (*a.values(), *b.values())), "invalid paired outcomes")

    def probability(flags):
        count = sum(flags)
        return dict(estimate=count/k, upper=upper(count, k, limits.alpha/m))

    new = probability(1-b[candidate] for a, b in pairs)
    delta = sum(sum(b.values())-sum(a.values()) for a, b in pairs)/k
    risks, reasons = {}, []
    if k < limits.minimum_k(len(old)):
        reasons.append("insufficient_K")
    if new["upper"] > limits.new:
        reasons.append("candidate_risk")
    for rid in old:
        item = dict(g=probability(a[rid] and not b[rid] for a, b in pairs),
                    q0=probability(1-a[rid] for a, b in pairs),
                    q1=probability(1-b[rid] for a, b in pairs))
        risks[rid] = item
        for metric, bound in (("g", limits.damage), ("q0", limits.warning), ("q1", limits.warning)):
            if item[metric]["upper"] > bound:
                reasons.append(f"{metric}:{rid}")
    if delta <= 0:
        reasons.append("nonpositive_gain")
    return dict(q_new=new, incumbents=risks, delta_u=delta, m=m, k=k, reasons=reasons)


class RiskPolicy:
    def __init__(self, model, limits, block):
        self.model, self.limits, self.block = model, limits, block
        self.records = []
        self.timings = []

    def __call__(self, snap, candidate):
        start = perf_counter_ns()
        old = active(snap)
        jobs = old + (candidate,)
        deadline = max(r.deadline_s for r in jobs)
        paths, support = self.model.predict(snap, deadline, self.block, len(self.records),
                                            self.limits.samples)
        forecast_end = perf_counter_ns()
        screens, pairs = [], []
        timing = dict(forecast_ns=forecast_end-start, screening_ns=0, reject_ns=0, accept_ns=0)
        for path in paths:
            t = perf_counter_ns()
            proof = inspect_path(jobs, path, snap)
            screens.append((bool(proof.capacity), [r for r, _, _ in proof.critical]))
            t1 = perf_counter_ns()
            a = outcome(snap, candidate, path, False)
            t2 = perf_counter_ns()
            b = outcome(snap, candidate, path, True)
            t3 = perf_counter_ns()
            timing["screening_ns"] += t1-t
            timing["reject_ns"] += t2-t1
            timing["accept_ns"] += t3-t2
            check(not proof.capacity or not all(b.values()), "capacity contradiction")
            check(all(not b[r] for r in screens[-1][1]), "path contradiction")
            pairs.append((a, b))
        t = perf_counter_ns()
        stats = summarize_pairs(candidate.request_id, [r.request_id for r in old], pairs, self.limits)
        timing["summary_ns"] = perf_counter_ns()-t
        rid = candidate.request_id
        self.records.append(dict(request=rid, time=snap.time_s, support=support, risk=stats,
                                 pairs=pairs, screens=screens, paths=paths, snapshot=snap,
                                 candidate=candidate))
        timing["elapsed_ns"] = perf_counter_ns()-start
        timing["over_budget"] = timing["elapsed_ns"] > self.limits.budget_ms*1e6
        if timing["over_budget"]:
            stats["reasons"].append("budget")
        self.timings.append(timing)
        return AdmissionDecision(rid, snap.time_s, not stats["reasons"],
                                 "|".join(stats["reasons"]) or "pass", "C-risk-1",
                                 f"{self.block}/{rid}", (stats["q_new"]["upper"], stats["delta_u"]))
