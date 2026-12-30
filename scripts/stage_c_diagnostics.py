"""Post-hoc descriptions only. Never modify or rerun admissions with other limits."""
from collections import Counter
import csv
import json
import lzma
from pathlib import Path
import sys


def diagnostics(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    limits = meta["config"]["limits"]
    with (folder/"blocks.csv").open() as f:
        blocks = list(csv.DictReader(f))
    with lzma.open(folder/"decisions.jsonl.xz","rt") as f:
        rows = [json.loads(line) for line in f]
    for delay in meta["config"]["delays_s"]:
        for regime in ["all"]+meta["config"]["regimes"]:
            def selected(r):
                return float(r["delay"]) == delay and regime in ("all",r["regime"])
            group = [r for r in rows if selected(r)]
            count = Counter()
            count["requests"] = len(group)
            for b in blocks:
                if selected(b):
                    for key in ("accepted","delivered","control_delivered"):
                        count[key] += int(b[key])
            for d in group:
                if d["accepted"]:
                    continue
                risk = d["risk"]
                # Count records whose point estimates satisfy all numerical tests.
                point = (risk["delta_u"] > 0 and risk["q_new"]["estimate"] <= limits["new"] and
                         all(v["g"]["estimate"] <= limits["damage"] and
                             max(v["q0"]["estimate"], v["q1"]["estimate"]) <= limits["warning"]
                             for v in risk["incumbents"].values()))
                good = d["local"]["gain"] > 0
                count["point_pass_rejected"] += point
                count["positive_rejected"] += good
                count["positive_point_pass_rejected"] += point and good
                count["positive_candidate_risk"] += good and "candidate_risk" in risk["reasons"]
                count["positive_singleton"] += good and d["support"]["pool"] == 1
                count["positive_backoff"] += good and d["support"]["skipped"] > 0
            print(delay, regime, dict(count))


if __name__ == "__main__":
    diagnostics(Path(sys.argv[1]))
