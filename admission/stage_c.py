"""Development runs only. Record policy decisions before offline local diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import lzma
from pathlib import Path
import platform

import numpy as np
import yaml

from .continuation import outcome
from .e1 import filehash, write
from .entities import Instance, CapacityTrace, check, exact
from .metrics import summarize
from .risk import RiskPolicy, Limits
from .rolling import generate, model, BOOT, stream
from .simulator import Simulator

CONFIG = Path("configs/admission/stage_c.yaml")
BASE = "2e9e4c894d4ced0a3dcf1493a32ce2829032a96e"


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    limits = Limits(**cfg["limits"])
    check(cfg["seed"] == 42 and cfg["purpose"] == "stage-C-synthetic-validation", "split")
    check(limits.minimum_k(cfg["jobs"]-1) <= limits.samples, "risk bounds unreachable")
    return cfg


def offline(row, case):
    """Observed exogenous continuation without later requests. Never passed to policy."""
    s, r = row["snapshot"], row["candidate"]
    end = max([r.deadline_s] + [t.deadline_s for t in s.tasks])
    actual = [CapacityTrace(s.time_s, s.nodes)] + [
        a for a in case.trace if s.time_s < a.time_s < end]
    a, b = (outcome(s, r, actual, accept) for accept in (False, True))
    return dict(reject=a, accept=b, harmed=[i for i in a if a[i] and not b[i]],
                gain=sum(b.values())-sum(a.values()))


def encode(path):
    return [[s.time_s] + [float(n.rate) for n in s.nodes if n.role != "manager"] for s in path]


def shared_capacity(case, plant, control):
    # Exact telescoping sums avoid rounding each rate * dt at policy-dependent cuts.
    horizon = plant.horizon
    check(horizon == control.horizon, "different horizon")
    expected = 0
    for i, sample in enumerate(case.trace):
        start = exact(sample.time_s)
        if start >= horizon:
            break
        stop = min(horizon, exact(case.trace[i+1].time_s)) if i+1 < len(case.trace) else horizon
        expected += (stop-start)*sum(n.safe for n in sample.nodes)
    for sim in (plant, control):
        integrated = sum(exact(r.capacity_cycles_per_s)*(exact(r.end_s)-exact(r.start_s))
                         for r in sim.ledger if r.kind == "compute")
        check(integrated == expected, "ledger disagrees with exogenous capacity")
    return float(expected)


def evaluate(job):
    regime, load, block, text, delay = job
    case = Instance.from_json(text)
    key = dict(regime=regime, load=load, block=block, delay=delay)
    policy = RiskPolicy(model(regime), Limits(**config()["limits"]), block)
    plant = Simulator(case, release_delay_s=delay).run(policy)
    control = Simulator(case, release_delay_s=delay).run()
    scores = summarize(case, plant)
    ref = summarize(case, control)
    check(scores["original"] == ref["original"], "unmatched control")
    capacity = shared_capacity(case, plant, control)
    timings, details = [], []
    for row, timing, duration, d in zip(policy.records, policy.timings, plant.decision_ns,
                                        plant.decisions, strict=True):
        rid = row["request"]
        timings.append(dict(**key, request=rid, **timing, total_ns=duration))
        diag = offline(row, case)
        details.append(dict(**key, request=rid, at=row["time"], accepted=d.accepted,
                            reason=d.reason, support=row["support"], risk=row["risk"],
                            local=diag, status=plant.status[rid], end_s=plant.closed[rid],
                            control=control.status[rid], control_end_s=control.closed[rid],
                            paths=[encode(path) for path in row["paths"]], pairs=row["pairs"],
                            screens=row["screens"]))
    summary = dict(**key, sha256=sha256(text.encode()).hexdigest(), **scores,
                   exact_capacity=capacity, raw_capacity_gap=scores["safe_cycles"]-ref["safe_cycles"],
                   control_delivered=ref["delivered"], control_rate=ref["on_time_rate"],
                   difference=scores["on_time_rate"]-ref["on_time_rate"],
                   exposed=sum(len(d["risk"]["incumbents"]) for d in details if d["accepted"]),
                   harmed=sum(len(d["local"]["harmed"]) for d in details if d["accepted"]),
                   rejected_harms=sum(len(d["local"]["harmed"]) for d in details if not d["accepted"]),
                   positive_rejected=sum(not d["accepted"] and d["local"]["gain"] > 0 for d in details),
                   backed_off=sum(d["support"]["skipped"] > 0 for d in details))
    return summary, timings, details


def aggregate(cfg, blocks, timings, out):
    n = cfg["blocks"]
    samples = stream(BOOT, 0).integers(n, size=(cfg["bootstrap"], n))
    results = []
    for regime in cfg["regimes"]:
        for load in cfg["loads"]:
            baseline = None
            for delay in cfg["delays_s"]:
                def select(rows):
                    return [v for v in rows if (v["regime"],v["load"],v["delay"]) == (regime,load,delay)]
                group = select(blocks)
                check([r["block"] for r in group] == list(range(n)), "block mismatch")
                def values(field):
                    return np.array([r[field] for r in group])
                def interval(data):
                    return np.percentile(data[samples].mean(1), [2.5,97.5])
                rates = values("on_time_rate")
                if delay == 0:
                    baseline = rates
                loss = rates-baseline
                lo, hi = interval(values("difference"))
                dl, dh = interval(loss)
                times = select(timings)
                p50, p95 = np.percentile([v["total_ns"]/1e6 for v in times], [50,95])
                row = dict(regime=regime, load=load, delay=delay, control=values("control_rate").mean(),
                           completion=rates.mean(), admission=values("admission_rate").mean(),
                           delta=values("difference").mean(), lo=lo, hi=hi, delay_delta=loss.mean(),
                           delay_lo=dl, delay_hi=dh, p50_ms=p50, p95_ms=p95,
                           over=sum(t["over_budget"] for t in times))
                for f in ("original","accepted","delivered","control_delivered","exposed","harmed",
                          "rejected_harms","positive_rejected","backed_off"):
                    row[f] = values(f).sum()
                results.append(row)
    write(out/"summary.csv", results)


def run(out, workers, replay=None):
    cfg = config()
    entries = [(regime, load, b, generate(cfg,regime,load,b).to_json())
               for regime in cfg["regimes"] for load in cfg["loads"] for b in range(cfg["blocks"])]
    if replay:
        with lzma.open(replay/"inputs.jsonl.xz", "rt") as f:
            saved = [tuple(json.loads(line)) for line in f]
        check(entries == saved, "changed inputs")
        entries = saved
    with lzma.open(out/"inputs.jsonl.xz", "wt", preset=3) as f:
        for e in entries:
            print(json.dumps(e), file=f)
    jobs = [(*e, delay) for e in entries for delay in cfg["delays_s"]]
    rows, timings = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool, lzma.open(
            out/"decisions.jsonl.xz", "wt", preset=3) as f:
        for row, times, decisions in pool.map(evaluate, jobs):
            rows.append(row)
            timings.extend(times)
            for d in decisions:
                print(json.dumps(d, allow_nan=False, separators=(",", ":")), file=f)
            if len(rows) % 10 == 0:
                print(len(rows), "of", len(jobs), flush=True)
    write(out/"blocks.csv", rows)
    write(out/"timing.csv", timings)
    aggregate(cfg, rows, timings, out)
    sources = sorted(Path("admission").glob("*.py")) + [
        CONFIG, Path("configs/admission/e1.yaml"), Path("environment/events.py"),
        Path("tests/admission/test_stage_c.py")]
    meta = dict(base=BASE, synthetic=True, config=cfg, python=platform.python_version(),
                numpy=np.__version__, yaml=yaml.__version__, instances=len(entries),
                episodes=len(rows), decisions=len(timings), pairs=len(timings)*cfg["limits"]["samples"],
                sources={str(p):filehash(p) for p in sources},
                files={p.name:filehash(p) for p in sorted(out.iterdir())})
    if replay:
        original = json.loads((replay/"manifest.json").read_text())
        check(original["sources"] == meta["sources"], "changed implementation")
        for name in ("blocks.csv", "inputs.jsonl.xz", "decisions.jsonl.xz"):
            check(filehash(replay/name) == original["files"][name] == meta["files"][name], name)
        print("Replay verified: inputs, paired decisions, local outcomes and blocks")
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
    print("DONE", meta["instances"], meta["episodes"], meta["decisions"], meta["pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.workers, args.replay)
