"""Verify saved certificates and paired results, without rerunning the search."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from baselines.rules import RULES
from environment.entities import Scenario
from experiments.scenarios import config, digest
from experiments.stage2 import file_hash, summarize, validate
from offline.certificate import require, verify


def read_csv(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit(root):
    meta = read_json(root/"manifest.json")
    cfg = read_json(root/"config.json")
    require(config() == cfg, "configuration")
    for name, expected in meta["files"].items():
        require(file_hash(root/name) == expected, name)
    for name, expected in meta["sources"].items():
        require(file_hash(Path(name)) == expected, name)
    data = read_json(root/"instances.json")
    rows = read_csv(root/"episodes.csv")
    schedules = defaultdict(list)
    for r in read_csv(root/"schedules.csv"):
        schedules[r["case"], r["rule"]].append(r)
    controls = {"S00", *("small-"+t for t in cfg["templates"])}
    observed = {}
    for row in rows:
        case, rule = row["case"], row["rule"]
        key = case, rule
        require(key not in observed and row["status"] == "terminated", "invalid episode")
        require(row["sha256"] == data[case]["sha256"], "unpaired case")
        require(len(schedules[key]) == int(row["tasks"]), "trace length")
        row["mft"] = float(row["mft"])
        observed[key] = row["mft"]
    keys = {(case, rule) for case in data for rule in RULES} | {(c, "Oracle") for c in controls}
    require(keys == set(observed) == set(schedules), "episode set")
    for name, record in data.items():
        scenario = Scenario.from_json(json.dumps(record["scenario"]))
        require(digest(scenario) == record["sha256"], "scenario hash")
        if name not in controls:
            continue
        proof = read_json(root/f"proof-{name}.json")
        require(proof["sha256"] == record["sha256"], "proof input")
        metrics, trace = validate(verify(scenario, proof), scenario)
        require(metrics["mft"] == observed[name, "Oracle"] <= min(observed[name, r] for r in RULES),
                "minimum versus baselines")
        for actual, saved in zip(trace, schedules[name, "Oracle"], strict=True):
            for k in ("task", "order", "resource", "ready", "start", "finish"):
                require(str(actual[k]) == saved[k], f"optimal trace {name}/{k}")
        print(name, "verified nodes", proof["nodes"], "leaves", proof["leaves"], "MFT", metrics["mft"])
    actual = [{k: str(v) for k, v in r.items()} for r in summarize(rows, cfg)]
    require(actual == read_csv(root/"mft.csv"), "MFT table")
    print("Verified", len(data), "instances,", len(rows), "episodes and all MFT means")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("results/stage2/data"))
    audit(parser.parse_args().data)
