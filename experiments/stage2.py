"""Paired stage-two acceptance. Policies receive only immutable observations."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import platform

import numpy
import yaml

from baselines.rules import RULES, dispatch
from environment.entities import Scenario
from environment.generator import s00
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import generate, digest, rate, TOPOLOGIES
from offline.oracle import solve
from offline.certificate import verify


def inputs(cfg):
    templates = cfg["templates"]
    if templates != dict(zip(("T01", "T02", "T03"), TOPOLOGIES)):
        raise ValueError("template mismatch")
    yield "S00", "control", "S00", s00()
    for name, topology in sorted(templates.items()):
        small = {**cfg["scenario"], **cfg["small"]}
        yield "small-" + name, "control", name, generate(0, "diagnostic", topology, **small)[1]
        start = cfg["first_instance"]
        for i in range(start, start + cfg["instances_per_template"]):
            case = generate(i, "diagnostic", topology, **cfg["scenario"])[1]
            yield f"{name}-{i:03}", "paired", name, case


def run_rule(case, rule):
    env = SchedulingEnv()
    obs = env.reset(scenario=case)
    while True:
        obs, _, done, cut, _ = env.step(dispatch(obs, rule))
        if cut:
            raise RuntimeError("unexpected truncation")
        if done:
            return env


def validate(env, case):
    result = env.get_metrics()
    schedule = env.export_schedule()
    tasks = {t.id: t for order in case.orders for t in order.tasks}
    rows = {r["task"]: r for r in schedule}
    if result["status"] != "terminated" or len(rows) != len(schedule) or rows.keys() != tasks.keys():
        raise ValueError("invalid completion")
    flow = []
    for order in case.orders:
        for t in order.tasks:
            row = rows[t.id]
            ready = max([order.arrival] + [rows[p]["finish"] for p in t.predecessors])
            if (row["resource"] != t.resource or row["ready"] != ready or row["start"] < ready
                    or row["finish"] != row["start"] + t.duration):
                raise ValueError("invalid task assignment or realized duration")
        flow.append(max(rows[t.id]["finish"] for t in order.tasks) - order.arrival)
    total = fsum(flow)
    reward = result["cumulative_reward"] - result["pre_decision_cost"]
    if (not isclose(reward, -total, rel_tol=1e-12, abs_tol=1e-9)
            or result["mft"] != total / len(flow)):
        raise ValueError("reward or MFT mismatch")
    return result, schedule


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n", encoding="utf8")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, cfg):
    groups = defaultdict(dict)
    hashes = {}
    expected = {f"{name}-{i:03}" for name in cfg["templates"]
                for i in range(cfg["first_instance"], cfg["first_instance"] + cfg["instances_per_template"])}
    for row in rows:
        if row["group"] != "paired":
            continue
        key, mode = row["case"], row["rule"]
        if (mode not in RULES or key not in expected or key in groups[mode] or row["status"] != "terminated"
                or hashes.setdefault(key, row["sha256"]) != row["sha256"]):
            raise ValueError("duplicate, failed or unpaired data")
        groups[mode][key] = row["mft"]
    if len(set(hashes.values())) != len(expected) or any(groups[m].keys() != expected for m in RULES):
        raise ValueError("incomplete or repeated instances")
    for label in (*sorted(cfg["templates"]), "all"):
        for mode in RULES:
            values = [v for k, v in groups[mode].items() if label == "all" or k.startswith(label + "-")]
            yield dict(template=label, rule=mode, instances=len(values), mft=fsum(values)/len(values))


def execute(cfg, dest, replay=None):
    dest.mkdir(parents=True, exist_ok=False)
    dump(dest/"config.json", cfg)
    data, results, paths, search = {}, [], [], []
    source = json.loads((replay/"instances.json").read_text(encoding="utf8")) if replay else None
    if replay and json.loads((replay/"config.json").read_text(encoding="utf8")) != cfg:
        raise ValueError("replay configuration mismatch")
    for key, group, template, case in inputs(cfg):
        if source is not None:
            case = Scenario.from_json(json.dumps(source[key]["scenario"]))
            if digest(case) != source[key]["sha256"]:
                raise ValueError("instance checksum")
        instance_id = digest(case)
        data[key] = dict(sha256=instance_id, scenario=json.loads(case.to_json()))
        scores = {}
        for mode in RULES + (("Oracle",) if group == "control" else ()):
            if mode == "Oracle":
                proof = solve(case, **cfg["oracle"])
                proof["sha256"] = instance_id
                dump(dest/f"proof-{key}.json", proof)
                if not proof["exact"]:
                    raise RuntimeError(f"{key} incomplete: {proof['stop']}")
                env = verify(case, proof)
                if proof["optimal_mft"] > min(scores.values()):
                    raise ValueError("oracle worse than a feasible rule")
                search.append(dict(case=key, sha256=instance_id, domain=proof["domain"],
                                   nodes=proof["nodes"], leaves=proof["leaves"], stop=proof["stop"],
                                   exact=proof["exact"], verified=True, optimal_mft=proof["optimal_mft"]))
            else:
                env = run_rule(case, mode)
            metrics, trace = validate(env, case)
            scores[mode] = metrics["mft"]
            results.append(dict(case=key, group=group, template=template, rule=mode, sha256=instance_id,
                                status=metrics["status"], mft=metrics["mft"], reward=metrics["cumulative_reward"],
                                pre_cost=metrics["pre_decision_cost"], tasks=len(trace)))
            for t in trace:
                paths.append(dict(case=key, rule=mode, **{k: t[k] for k in
                                  ("order", "task", "resource", "ready", "start", "finish")}))
        print(key, instance_id, scores, flush=True)
    if source is not None and data.keys() != source.keys():
        raise ValueError("unexpected instance list")
    dump(dest/"instances.json", data)
    write_csv(dest/"episodes.csv", results)
    write_csv(dest/"schedules.csv", paths)
    write_csv(dest/"oracle.csv", search)
    write_csv(dest/"mft.csv", list(summarize(results, cfg)))
    files = {p.name: file_hash(p) for p in sorted(dest.iterdir())}
    sources = {p.as_posix(): file_hash(p) for root in ("environment", "baselines", "offline", "experiments")
               for p in sorted(Path(root).glob("*.py"))}
    sources["scripts/stage2.py"] = file_hash(Path("scripts/stage2.py"))
    meta = dict(synthetic=True, phase=2, device="cpu", python=platform.python_version(),
                numpy=numpy.__version__, yaml=yaml.__version__, rules=RULES, cases=len(data),
                episodes=len(results), tasks=len(paths), files=files, sources=sources,
                rates={k: rate(t, **cfg["scenario"]) for k, t in cfg["templates"].items()})
    dump(dest/"manifest.json", meta)
    if replay:
        original = json.loads((replay/"manifest.json").read_text(encoding="utf8"))
        if (original["files"] != files or
                any(file_hash(replay/name) != h for name, h in files.items())):
            raise ValueError("archived or regenerated output differs")
        print("Replay verified", len(files), "data files")
    print("Completed", len(data), "cases,", len(results), "episodes,", len(paths), "tasks")
