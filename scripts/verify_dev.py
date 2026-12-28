"""Verify published synthetic development results without loading model weights."""
import argparse
import json
import math
from pathlib import Path

from baselines.rules import RULES
from coupling.features import VARIANTS
from evaluate import read_rows, summarize
from experiments.common import code_hash
from experiments.scenarios import config, TOPOLOGIES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(folder, index, runs=None):
    cfg = config()
    n = cfg["diagnostic_per_topology"]
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    audit = json.loads(index.read_text(encoding="utf8"))
    require(meta["synthetic"] and meta["root"] == 9401 and meta["config"] == cfg
            and meta["code"] == code_hash(), "unexpected experiment")
    expected = [(t, i) for t in TOPOLOGIES for i in range(n)]
    require([(t, i) for t, i, _ in meta["cases"]] == expected, "instance keys")
    ids = {(t, i): h for t, i, h in meta["cases"]}
    diagnostic = set(ids.values())
    require(len(diagnostic) == len(expected), "repeated instance digest")
    records = []
    for mode in RULES + VARIANTS:
        checkpoint, step = "", 0
        if mode in VARIANTS:
            checkpoint = audit["sha256"][f"{mode}/best.pt"]
            step = audit["runs"][mode]["best_event"]
            require(meta["checkpoints"][mode] == dict(sha256=checkpoint, event=step),
                    f"checkpoint mismatch for {mode}")
            if runs is not None:
                for filename in ("episodes.csv", "validation.csv"):
                    hashes = {r["sha256"] for r in read_rows(runs/mode/filename)}
                    require(diagnostic.isdisjoint(hashes), f"overlap with {mode}/{filename}")
        rows = read_rows(folder/f"{mode}.csv")
        for row in rows:
            key = (row["topology"], int(row["instance"]))
            require(row["mode"] == mode and row["sha256"] == ids[key] and
                    row["checkpoint"] == checkpoint and int(row["step"]) == step and
                    int(row["events"]) > 0, f"invalid record {mode} {key}")
        records.extend(rows)
        elapsed = math.fsum(float(r["seconds"]) for r in rows)
        prediction = sum(int(r["prediction_ns"]) for r in rows) / 1e9
        print(f"{mode} rows={len(rows)} elapsed_s={elapsed:.3f} predictor_s={prediction:.3f}")
    means, contrasts = summarize(records, cfg, n)
    for filename, computed in (("summary.csv", means), ("contrasts.csv", contrasts)):
        stored = read_rows(folder/filename)
        require(len(stored) == len(computed), filename)
        for row, actual in zip(stored, computed):
            for key, value in actual.items():
                match = (row[key] == value if isinstance(value, str)
                         else math.isclose(float(row[key]), float(value), rel_tol=1e-12, abs_tol=1e-12))
                require(match, f"{filename} {key}")
    print(f"Verified {len(records)} records, {len(ids)} instances and both summary tables.")
    if runs is not None:
        print("No diagnostic overlap with logged training or validation instances.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", type=Path, default=Path("results/v2/paired"))
    parser.add_argument("--index", type=Path, default=Path("results/v2/training_index.json"))
    parser.add_argument("--runs", type=Path, help="Optional private training archive for overlap checks")
    args = parser.parse_args()
    verify(args.paired, args.index, args.runs)
