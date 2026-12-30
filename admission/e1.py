"""Stage B only: all-accept E1 replay, forecasts and non-pruning diagnostics."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import lzma
from pathlib import Path
import platform
from statistics import fmean

import numpy as np
import yaml

from .e1_cases import build, visible_batch
from .entities import Instance, check
from .feasibility import inspect_path
from .metrics import summarize
from .scheduler import dispatch
from .simulator import Simulator
from .supply import Forecaster, METHODS

CONFIG = Path("configs/admission/e1.yaml")
BASE = "11c28e1383eef1fdea331fdaee5e3fc717eb168d"


def read_config():
    cfg = yaml.safe_load(CONFIG.read_text())
    check(cfg["purpose"] == "stage-B-synthetic-E1" and cfg["seed"] == 42, "wrong purpose")
    return cfg


@lru_cache(maxsize=4)
def fitted(regime):
    return Forecaster(read_config(), regime)


def rates(path):
    return np.array([[float(n.rate) for n in s.nodes if n.role != "manager"] for s in path])


def play(case):
    snapshots = []

    def observe(s):
        if s.tasks and not snapshots:
            snapshots.append(s)
        return dispatch(s)

    sim = Simulator(case).run(scheduler=observe)
    return snapshots[0], sim


def forecast_batch(model, snapshot, method, block):
    jobs = visible_batch(snapshot)
    deadline = max(r.deadline_s for r in jobs)
    paths = model.predict(snapshot, deadline, method, block)
    failures, details = [], []
    for k, path in enumerate(paths):
        # A single all-accept playback. No paired admission branches.
        predicted = Instance(snapshot.time_s+model.cfg["step_s"], jobs, snapshot.history[:-1]+path)
        bounds = inspect_path(jobs, path)
        sim = Simulator(predicted).run()
        flags = [int(sim.status[r.request_id] != "delivered") for r in jobs]
        check(not bounds.flagged or any(flags), "inconsistent scenario certificate")
        check(all(sim.status[rid] != "delivered" for rid,_,_ in bounds.critical), "invalid path proof")
        failures.append(flags)
        details.append(dict(k=k, rates=rates(path).tolist(), failed=flags,
                            overload=bool(bounds.capacity), path=bool(bounds.critical)))
    return np.mean(failures, axis=0), details


def evaluate(entry):
    name, block, text = entry
    cfg = read_config()
    case = Instance.from_json(text)
    spec = dict(cfg["default"], **cfg["conditions"][name])
    snap, sim = play(case)
    check(visible_batch(snap) == case.requests, "snapshot mismatch")
    meta = dict(condition=name, block=block)
    summary = summarize(case, sim)
    true_path = case.trace[cfg["window_steps"]:]
    actual = rates(true_path)
    proof = inspect_path(case.requests, true_path)
    failed = [int(sim.status[r.request_id] != "delivered") for r in case.requests]
    violations = int(proof.flagged and not any(failed))
    wrong = sum(sim.status[rid] == "delivered" for rid,_,_ in proof.critical)
    check(violations == wrong == 0, "realized path certificate contradicts completion")
    work = sum(t.work_cycles for r in case.requests for t in r.tasks)
    capacity = float(actual.sum()*cfg["step_s"])
    corr = np.corrcoef(actual.T)[0,1] if min(actual.std(0)) > 1e-10 else None
    row = dict(**meta, sha256=sha256(text.encode()).hexdigest(), jobs=len(failed),
               delivered=summary["delivered"], miss=fmean(failed), work=work, available=capacity,
               nominal_load=work/(cfg["step_s"]*cfg["window_steps"]*8), accessible_load=work/capacity,
               mean_D=actual[:,0].mean(), mean_E=actual[:,1].mean(),
               sd_D=actual[:,0].std(), sd_E=actual[:,1].std(), corr=corr,
               capacity_flag=int(bool(proof.capacity)), critical_flag=int(bool(proof.critical)),
               flagged=int(proof.flagged), any_failure=int(any(failed)), false_alarm=violations,
               unflagged_failure=int(not proof.flagged and any(failed)),
               critical_ids=len(proof.critical), wrong_ids=wrong,
               certificate=json.dumps(dict(capacity=proof.capacity,
                   critical=[(rid, delay if np.isfinite(delay) else "infinite", budget)
                             for rid, delay, budget in proof.critical]), allow_nan=False))
    outcomes = [dict(**meta, request=r.request_id, status=sim.status[r.request_id],
                     end_s=sim.closed[r.request_id], missed=failed[i]) for i,r in enumerate(case.requests)]
    scores = []
    draws = {}
    model = fitted(spec["supply"])
    for method in METHODS:
        risks, series = forecast_batch(model, snap, method, block)
        draws[method] = series
        # Exclude the already known first interval from all forecast errors.
        paths = np.array([s["rates"] for s in series])[:,1:,:]
        err = paths.mean(0)-actual[1:]
        error = np.abs(paths-actual[None,1:,:]).mean()
        spread = np.abs(paths[:,None]-paths[None,:]).mean()
        energy = (np.linalg.norm(paths-actual[None,1:,:], axis=(1,2)).mean()
                  - .5*np.linalg.norm(paths[:,None]-paths[None,:], axis=(2,3)).mean())
        scores.append(dict(**meta, method=method, k=len(series), energy=energy, mae=np.abs(err).mean(),
                           mse=(err**2).mean(), crps=error-.5*spread,
                           predicted=risks.mean(), observed=fmean(failed),
                           brier=((risks-failed)**2).mean(),
                           alarm_p=fmean(int(s["overload"] or s["path"]) for s in series)))
        for outcome, risk in zip(outcomes, risks, strict=True):
            outcome[method] = risk
    return row, outcomes, scores, dict(**meta, paths=draws)


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def filehash(p):
    return sha256(p.read_bytes()).hexdigest()


def run(out, workers, replay=None):
    from .e1_summary import aggregate
    cfg = read_config()
    entries = [(name, i, build(cfg, name, i).to_json()) for name in cfg["conditions"]
               for i in range(cfg["blocks"])]
    if replay:
        with lzma.open(replay/"inputs.jsonl.xz", "rt") as f:
            saved = [tuple(json.loads(line)) for line in f]
        check(entries == saved, "replay inputs changed")
        entries = saved
    with lzma.open(out/"inputs.jsonl.xz", "wt", preset=3) as raw:
        for entry in entries:
            raw.write(json.dumps(entry)+"\n")
    rows, outcomes, scores = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool, lzma.open(
            out/"scenarios.jsonl.xz", "wt", preset=3) as paths:
        for row, requests, methods, details in pool.map(evaluate, entries):
            rows.append(row)
            outcomes.extend(requests)
            scores.extend(methods)
            paths.write(json.dumps(details, allow_nan=False, separators=(",",":"))+"\n")
            if len(rows)%cfg["blocks"] == 0:
                print(row["condition"], len(rows), "blocks complete", flush=True)
    write(out/"blocks.csv", rows)
    write(out/"requests.csv", outcomes)
    write(out/"forecasts.csv", scores)
    aggregate(cfg, rows, outcomes, scores, out)
    sources = sorted(Path("admission").glob("*.py"))+[CONFIG, Path("environment/events.py")]
    files = {p.name:filehash(p) for p in sorted(out.iterdir())}
    meta = dict(stage="B", base=BASE, seed=cfg["seed"], synthetic=True, python=platform.python_version(),
                machine=platform.machine(), system=platform.system(), numpy=np.__version__,
                yaml=yaml.__version__, config=cfg, sources={str(p):filehash(p) for p in sources},
                files=files, blocks=len(rows), original_requests=len(outcomes), forecasts=len(scores))
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
    if replay:
        old = json.loads((replay/"manifest.json").read_text())
        check(old == meta and all(filehash(replay/p) == h for p,h in files.items()), "replay mismatch")
        print("Complete replay matches all files")
    print("DONE", len(rows), len(outcomes), len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.workers, args.replay)
