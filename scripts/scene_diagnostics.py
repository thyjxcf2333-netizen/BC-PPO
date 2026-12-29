"""Run one fixed, paired synthetic diagnostic batch. Always use a new output path."""
import argparse
import csv
from hashlib import sha256
import json
import lzma
from pathlib import Path
import platform
import sys
import traceback

import numpy
import yaml

from experiments.scenarios import digest
from scene_diagnostics.generate import config, generate, calibration
from scene_diagnostics.measure import MODES, EVENT_FIELDS, simulate, summarize


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def run(out):
    cfg = config()
    meta = dict(synthetic=True, config=cfg, python=platform.python_version(),
                numpy=numpy.__version__, yaml=yaml.__version__, modes=MODES,
                base="c304d688d8232ca5c8a61b73af8fc2cb174ef912", calibration={}, cases=[])
    paths = [Path("configs/v2/scenes.yaml"), Path("scripts/scene_diagnostics.py")]
    for folder in ("scene_diagnostics", "environment", "baselines", "coupling", "experiments"):
        paths.extend(sorted(Path(folder).glob("*.py")))
    meta["sources"] = {p.as_posix(): hash_file(p) for p in paths}
    rows = []
    with (lzma.open(out/"cases.jsonl.xz", "wt", encoding="utf8", preset=3) as cases,
          lzma.open(out/"events.csv.xz", "wt", newline="", encoding="utf8", preset=3) as raw,
          lzma.open(out/"contests.csv.xz", "wt", newline="", encoding="utf8", preset=3) as hitfile):
        events = csv.writer(raw, lineterminator="\n")
        contests = csv.writer(hitfile, lineterminator="\n")
        events.writerow(EVENT_FIELDS)
        contests.writerow(EVENT_FIELDS[:5]+["domain", "resource", "ready", "free"])
        for name, spec in cfg["scenes"].items():
            meta["calibration"][name] = calibration(spec)
            for i in range(cfg["instances"]):
                case, templates = generate(cfg, name, i)
                identity = digest(case)
                meta["cases"].append(dict(scene=name, index=i, sha256=identity, templates=templates))
                cases.write(case.to_json()+"\n")
                for mode in MODES:
                    row = simulate(case, name, i, mode, events, contests, out/"errors")
                    if row["sha256"] != identity:
                        raise ValueError("changed case")
                    rows.append(row)
            print(name, len(rows), "episodes complete", flush=True)
    summary = list(summarize(rows, cfg["instances"]))
    save(out/"episodes.csv", rows)
    save(out/"summary.csv", summary)
    meta["files"] = {p.name: hash_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out/"manifest.json").write_text(json.dumps(meta, separators=(",", ":"), allow_nan=False)+"\n",
                                    encoding="utf8")
    for row in summary:
        print(row["scene"], row["mode"], row["events"], row["any_share"], row["both_share"])
    print("COMPLETE", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    try:
        run(args.out)
    except Exception:
        (args.out/"failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        sys.exit(1)
