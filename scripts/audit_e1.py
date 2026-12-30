"""Independent E1 archive checks and per-lead capacity errors. No simulator imports."""
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import lzma
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean
import sys


def require(test, info):
    if not test:
        raise ValueError(info)


def audit(folder, output):
    def rows(name):
        with (folder / (name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    def key(r):
        return r["condition"], int(r["block"])

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    meta = json.loads((folder/"manifest.json").read_bytes())
    cfg = meta["config"]
    for name, h in meta["files"].items():
        require(digest((folder/name).read_bytes()) == h, name)
    expected = {(c, i) for c in cfg["conditions"] for i in range(cfg["blocks"])}
    blocks = {key(r): r for r in rows("blocks")}
    require(set(blocks) == expected and len(rows("blocks")) == len(expected), "block coverage")
    outcomes = defaultdict(list)
    for r in rows("requests"):
        outcomes[key(r)].append(r)
    require(set(outcomes) == expected, "requests")
    errors = defaultdict(list)
    work = {}
    methods = {"persistence": 1, "history": 1, "joint": cfg["samples"]}
    counts = defaultdict(int)
    seen = set()
    with lzma.open(folder/"inputs.jsonl.xz", "rt") as inputs, lzma.open(
            folder/"scenarios.jsonl.xz", "rt") as scenarios:
        for raw, samples in zip(inputs, scenarios, strict=True):
            c, i, text = json.loads(raw)
            k = c, i
            b, results = blocks[k], outcomes[k]
            paths = json.loads(samples)
            require(key(paths) == k and k not in seen and digest(text.encode()) == b["sha256"], k)
            seen.add(k)
            case = json.loads(text, parse_float=Decimal)
            require([r["request"] for r in results] == [r["request_id"] for r in case["requests"]], k)
            for r in case["requests"]:
                w = [t["work_cycles"] for t in r["tasks"]]
                require(sum(w) == 16 and work.setdefault((i, r["request_id"]), w) == w, k)
            actual = [[float(max(0, n["effective_capacity_cycles_per_s"]-n["reserved_capacity_cycles_per_s"]))
                       if n["reachable"] else 0 for n in s["nodes"] if n["role"] != "manager"]
                      for s in case["trace"][cfg["window_steps"]:]]
            require(isclose(sum(map(sum, actual)), 30 if c == "unreachable" else 80), k)
            failures = [int(r["status"] != "delivered") for r in results]
            require(failures == [int(r["missed"]) for r in results] and
                    isclose(fmean(failures), float(b["miss"])), k)
            counts["requests"] += len(results)
            counts["delivered"] += len(results)-sum(failures)
            counts["failure_blocks"] += int(any(failures))
            counts["flags"] += int(b["flagged"])
            counts["false_alarms"] += int(b["flagged"]) * int(not any(failures))
            require(set(paths["paths"]) == set(methods), k)
            for method, draws in paths["paths"].items():
                require(len(draws) == methods[method], k)
                for d in draws:
                    require(d["rates"][0] == actual[0] and len(d["rates"]) == len(actual), k)
                    require(not (d["overload"] or d["path"]) or any(d["failed"]), k)
                    counts["scenarios"] += 1
                    counts["path_flags"] += int(d["path"])
                for j, r in enumerate(results):
                    require(fmean(d["failed"][j] for d in draws) == float(r[method]), k)
                for lead in range(1, len(actual)):
                    for j, y in enumerate(actual[lead]):
                        errors[c, method, lead].append(fmean(d["rates"][lead][j] for d in draws)-y)
    require(seen == expected and not counts["false_alarms"], "coverage or false alarm")
    with output.open("x", newline="", encoding="utf8") as f:
        dest = csv.writer(f, lineterminator="\n")
        dest.writerow(["condition", "method", "lead_s", "node_observations", "mae", "rmse"])
        for group, err in sorted(errors.items()):
            dest.writerow([*group, len(err), fmean(map(abs, err)), sqrt(fmean(e*e for e in err))])
    print("PASS", len(seen), "blocks", dict(counts))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
