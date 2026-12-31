"""Post-hoc sensitivity only. Change the model's MC stream for ALL grid cells."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import statistics

from admission.gap_tree import CFG, cells, evaluate
from admission.e1 import write


def rerun(args):
    namespace, c = args
    CFG["namespace"] = namespace  # private worker, same root 42
    rows, raw, _ = evaluate(c)
    sample = [r for r in rows if r["gate"]=="damage" and r["accuracy"]==0.8]
    best = max((r for r in sample if r["method"]!="optimal"), key=lambda r:r["rate"])
    n = len(raw["base"])
    root = {i//n: (float_from(q0)-float_from(q1)) for p,g,i,path,q0,q1,v in raw["nodes"]
            if p==0.8 and g=="damage" and not path and q1!="None"}
    return dict(namespace=namespace, cell=c["cell"], method=best["method"],
                rate=best["rate"], online=best["online"], loss=best["loss"],
                history=best["history"], quiet_reject_margin=root.get(0),
                busy_reject_margin=root.get(1))


def float_from(q):
    from fractions import Fraction
    return float(Fraction(q))


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(rerun, ((ns,c) for ns in (104,105,106) for c in cells())))
    write(Path(sys.argv[1]),rows)
    for ns in (104,105,106):
        sample = [r for r in rows if r["namespace"]==ns]
        print(ns, "gap pp",100*statistics.mean(r["loss"] for r in sample),
              "history pp",100*statistics.mean(r["history"] for r in sample),
              "cells >=10pp",[r["cell"] for r in sample if r["loss"]>=0.10])
