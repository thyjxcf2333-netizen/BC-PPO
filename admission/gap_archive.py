"""Stage C trajectory audit. Bound only; never use hindsight as an online baseline."""
import argparse
import json
import lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .entities import Instance, check
from .e1 import write, filehash
from .gap import expand, follow, path_metrics, hindsight, LIMIT, MASKS, RULES
from .rolling import model

C = Path("results/admission/stage_c")


def archived(args):
    regime, load, block, data = args
    case = Instance.from_json(data)
    forecast = model(regime)
    times = []
    t = expand(case, lambda s, d, k: forecast.predict(s, d, block, k, LIMIT.samples)[0], {}, times)
    key = dict(regime=regime, load=load, block=block)
    rows = []
    for gate in MASKS:
        upper = hindsight(t, gate)
        for method in RULES:
            path = follow(t, gate, method)
            rows.append(dict(**key, gate=gate, method=method, path=path, upper=upper,
                             **path_metrics(t, gate, path)))
    return rows, dict(**key, rows=t.rows, leaves=t.leaves), times


def main(out, workers):
    check(filehash(C/"inputs.jsonl.xz") == json.loads((C/"manifest.json").read_text())
          ["files"]["inputs.jsonl.xz"], "input integrity")
    with lzma.open(C/"inputs.jsonl.xz", "rt") as f:
        entries = [json.loads(line) for line in f]
    out.mkdir(parents=True)
    rows, times = [], []
    with ProcessPoolExecutor(workers) as pool, lzma.open(out/"archive.jsonl.xz", "wt") as f:
        for i, (items, raw, ms) in enumerate(pool.map(archived, entries)):
            rows.extend(items)
            times.extend(ms)
            print(json.dumps(raw, separators=(",", ":")), file=f)
            if (i+1)%10 == 0:
                print(i+1, "of", len(entries), flush=True)
    c = [r for r in rows if r["method"] == "greedy" and r["gate"] == "C"]
    check(len(c) == 60 and tuple(sum(r[k] for r in c) for k in ("delivered","accepted","harmed"))
          == (233,239,1), "C reconstruction")
    write(out/"archive.csv", rows)
    print("exact C replay totals checked; unique computations", len(times), "max ms", max(times))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    main(a.out, a.workers)
