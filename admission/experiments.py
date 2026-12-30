"""E0 only. Save evidence, then verify deterministic replay from persisted inputs."""
import argparse
import csv
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import traceback

import numpy
import yaml

from .entities import Instance, check
from .generator import cases
from .metrics import summarize
from .scheduler import VERSION
from .simulator import Simulator, admit


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    def convert(x):
        if isinstance(x, Fraction):
            return float(x)
        raise TypeError(type(x))
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False,
                               default=convert)+"\n", encoding="utf8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fixture(rejections):
    def policy(snapshot, request):
        accept = request.request_id not in rejections
        return replace(admit(snapshot, request), accepted=accept,
                       reason="fixture_accept" if accept else "fixture_reject", policy_version="E0-fixed-v1")
    return policy


def execute(out, config, commit, replay=None):
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    check(re.fullmatch("[0-9a-f]{40}", commit), "provide the source commit")
    sources = sorted(Path("admission").glob("*.py")) + [Path("environment/events.py")]
    meta = dict(stage="A", purpose="synthetic E0 correctness only", commit=commit,
                python=platform.python_version(), numpy=numpy.__version__, yaml=yaml.__version__,
                system=platform.system(), architecture=platform.machine(), device="cpu",
                seed=cfg["seed"], scheduler=VERSION, policy="E0-fixed-v1",
                config_sha256=digest(config), sources={p.as_posix(): digest(p) for p in sources},
                cases={}, files={})
    fixtures = cases(cfg)
    if replay:
        prior = json.loads((replay/"manifest.json").read_text(encoding="utf8"))
        for field in ("config_sha256", "sources", "seed", "scheduler", "policy"):
            check(meta[field] == prior[field], "incompatible replay: "+field)
        check(set(fixtures) == set(prior["cases"]), "case mismatch")
        for filename, checksum in prior["files"].items():
            check(Path(filename).name == filename and digest(replay/filename) == checksum,
                  "damaged replay file: "+filename)
    dump(out/"config.json", cfg)
    requests, decisions, ledger, metrics, timing = [], [], [], [], []
    traces = {}
    for name, (generated, reject) in fixtures.items():
        filename = f"instance-{name}.json"
        raw = (replay/filename).read_text(encoding="utf8") if replay else generated.to_json()
        instance = Instance.from_json(raw)
        check(instance.to_json() == generated.to_json(), "input differs from fixed seed")
        (out/filename).write_bytes(raw.encode())
        meta["cases"][name] = dict(instance_sha256=digest(out/filename), reject_ids=reject)
        sim = Simulator(instance).run(fixture(reject))
        result = summarize(instance, sim)
        metrics.append(dict(case=name, **result))
        for r in instance.requests:
            rid = r.request_id
            requests.append(dict(case=name, request_id=rid, arrival_s=r.arrival_s, deadline_s=r.deadline_s,
                                 state=sim.status[rid], closed_s=sim.closed[rid],
                                 valid_on_time=int(sim.status[rid] == "delivered")))
        for d, ns in zip(sim.decisions, sim.decision_ns, strict=True):
            decisions.append(dict(case=name, **asdict(d)))
            timing.append(dict(case=name, request_id=d.request_id, wall_ns=ns, simulation_delay_s=0))
        traces[name] = dict(events=sim.events, tasks=[asdict(rec) for rec in sim.records.values()])
        ledger.extend(dict(case=name, **asdict(row)) for row in sim.ledger)
        print(name, "delivered", result["delivered"], "/", result["original"],
              "used_cycles", result["used_cycles"], "bytes", result["transferred_bytes"])
    for file, values in (("requests", requests), ("decisions", decisions), ("resource_ledger", ledger),
                         ("episode_metrics", metrics), ("decision_timing", timing)):
        table(out/(file+".csv"), values)
    dump(out/"execution_trace.json", traces)
    meta["files"] = {p.name: digest(p) for p in sorted(out.iterdir())}
    dump(out/"manifest.json", meta)
    if replay:
        check(set(meta["files"]) == set(prior["files"]), "file list")
        for filename, checksum in meta["files"].items():
            if filename != "decision_timing.csv":
                check(prior["files"][filename] == checksum, "replay mismatch: "+filename)
        print("Verified all deterministic artifacts including traces and ledgers. Wall timings excluded.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/admission/e0.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    try:
        execute(args.out, args.config, args.commit, args.replay)
    except Exception:
        (args.out/"failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
