"""Aggregate every cell and independently audit probability and outcome identities."""
import argparse
import csv
import json
import lzma
from pathlib import Path
from statistics import mean
from fractions import Fraction as F

import numpy as np

from .e1 import write, filehash
from .entities import check
from .gap import MASKS, RULES
from .gap_tree import CFG, cells
from .gap_archive import C


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def avg(group, key):
    return mean(float(r[key]) for r in group)


def archive(root, out):
    rows = read(root/"archive.csv")
    original = [r for r in read(C/"blocks.csv") if float(r["delay"]) == 0]
    results = []
    for gate in MASKS:
        for method in RULES:
            group = [r for r in rows if r["gate"] == gate and r["method"] == method]
            check(len(group) == len(original) == 60, "unmatched blocks")
            values = {k:sum(int(r[k]) for r in group) for k in
                      ("delivered","upper","accepted","harmed","exposed","free")}
            for a,b in zip(group, original):
                check(all(a[k] == b[k] for k in ("load","regime","block")), "pairing")
                if gate == "C" and method == "greedy":
                    check(all(a[k] == b[k] for k in ("accepted","delivered","harmed","exposed")),
                          "C block replay")
                check(int(a["upper"]) >= int(a["delivered"]), "bound")
            diff = np.array([int(a["delivered"])-int(b["delivered"])
                             for a,b in zip(group,original)]).reshape(6,10).sum(0)/36
            rng = np.random.default_rng([42,103,999])
            ci = np.percentile(diff[rng.integers(10,size=(10000,10))].mean(1)*100,[2.5,97.5])
            results.append(dict(gate=gate,method=method,**values,
                                rate_pct=values["delivered"]/3.6,
                                offline_gap_pp=(values["upper"]-values["delivered"])/3.6,
                                vs_C_greedy_pp=diff.mean()*100,lo=ci[0],hi=ci[1]))
    write(out/"archive_summary.csv", results)


def grid(root,out):
    rows = read(root/"tree.csv")
    summary, comparisons = [], []
    for gate in MASKS:
        for p in CFG["signals"]:
            group = [r for r in rows if r["gate"] == gate and float(r["accuracy"]) == p]
            winners = []
            for c in cells():
                items = [r for r in group if int(r["cell"]) == c["cell"] and r["method"] in RULES]
                check([r["method"] for r in items] == list(RULES), "controls")
                best = max(items, key=lambda x:float(x["rate"]))
                winners.append(best)
                comparisons.append(dict(**c,accuracy=p,gate=gate,
                    **{r["method"]:r["rate"] for r in items},best=best["method"],
                    **{k:best[k] for k in ("rate","blind","online","history","loss","mistakes")}))
            for method in (*RULES, "optimal","best_by_cell"):
                sample = winners if method=="best_by_cell" else [r for r in group if r["method"]==method]
                gaps = [float(r["loss"]) for r in sample]
                summary.append(dict(gate=gate,accuracy=p,method=method,
                    **{k:100*avg(sample,k) for k in ("rate","online","blind","history","loss")},
                    zero=gaps.count(0), maximum=100*max(gaps),
                    ge5=sum(g>=CFG["material_pp"]/100 for g in gaps),
                    ge10=sum(g>=CFG["high_pp"]/100 for g in gaps),
                    positive_history=sum(float(r["history"])>0 for r in sample),
                    **{k:avg(sample,k) for k in ("accepted","harmed","exposed","free","mistakes","missed")}))
    write(out/"grid_summary.csv",summary)
    write(out/"comparisons.csv",comparisons)


def actions(root,out):
    # Group by actual observed information. Do not pick a favorable realized leaf.
    groups = {}
    with lzma.open(root/"tree.jsonl.xz","rt") as f:
        for line in f:
            raw = json.loads(line)
            m = len(raw["base"])
            for p,gate,method,i,path,events in raw["events"]:
                if gate != "damage" or method == "optimal" or p != 0.8:
                    continue
                base = raw["base"][i%m]
                x = base["case"]
                sig = i//m
                mass = F(4 if base["urgent"] == sig else 1,5*m)
                for k,e in enumerate(events):
                    r = base["rows"][e["prefix"]]
                    reports = [a for a in x["trace"] if a["time_s"] <= r["at"]]
                    visible = tuple(a["nodes"][0]["effective_capacity_cycles_per_s"] for a in reports)
                    key = (raw["cell"],method,sig,e["prefix"],base["urgent"] if k else "",visible)
                    item = dict(cell=raw["cell"],method=method,busy=sig,prefix=e["prefix"],
                                urgent=key[4],device_gross_history=str(visible),at=r["at"],
                                delta_u=r["stats"]["delta_u"],**{a:b for a,b in e.items() if a!="prefix"})
                    first,total = groups.get(key,(item,F()))
                    check(first == item,"ambiguous observation")
                    groups[key] = (first,total+mass)
    rows = [dict(**r,prob=float(m),weighted_loss=float(m)*r["loss"]) for r,m in groups.values()]
    for r in read(out/"comparisons.csv"):
        if r["gate"] == "damage" and r["accuracy"] == "0.8":
            for method in RULES:
                part = [e for e in rows if e["cell"]==int(r["cell"]) and e["method"]==method]
                check(abs(sum(e["prob"] for e in part)-4)<1e-9, "path mass")
                diff = float(r["online"])-float(r[method])
                check(abs(sum(e["weighted_loss"] for e in part)-diff)<1e-9,"action accounting")
    write(out/"actions.csv",sorted(rows,key=lambda r:-r["weighted_loss"]))


def main():
    p = argparse.ArgumentParser()
    for name in ("archive","grid","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    archive(args.archive,args.out)
    grid(args.grid,args.out)
    actions(args.grid,args.out)
    paths = [*Path("admission").glob("*.py"),*Path("configs/admission").glob("*.yaml"),
             Path("tests/admission/test_gap.py"), C/"inputs.jsonl.xz", C/"blocks.csv"]
    (args.out/"source.json").write_text(json.dumps({str(x):filehash(x) for x in sorted(paths)},indent=2))
    print("Verified every C block, prior probabilities and action losses for all three controls.")


if __name__ == "__main__":
    main()
