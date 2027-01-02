"""Inspect the matched design; no policy or hyperparameter updates."""
from pathlib import Path
from fractions import Fraction as F
import json
import lzma
import argparse
import csv
import numpy as np

from admission.cost_tree import dataset
from admission.complex_probe import load
from admission.e1 import write
from admission.entities import check


def audit(raw,scores,out):
    out.mkdir(parents=True)
    stats=[]
    with lzma.open(scores/"predictions.jsonl.xz","rt") as f:
        forecasts={(r["tag"],r["arm"]):np.array(r["d"]) for r in map(json.loads,f)}
    with (scores/"scores.csv").open() as f:
        runs={(r["tag"],r["arm"],int(r["cell"])):r["paths"] for r in csv.DictReader(f)
              if r["n"]=="48"}
    for tag in ("fit","main","loose"):
        a=dataset(raw/(tag+".jsonl.xz"))
        m=a.x[:,a.names.index("gain")]
        for k in range(5):
            ix=(a.step==k)
            d,c,o,_,ds,cs,os=a.y[ix].T
            def avg(v):
                return float(np.average(v,weights=a.weight[ix]))
            row=dict(tag=tag,step=k+1,contexts=int(ix.sum()),
                     unit_gain=avg(m[ix]==1),correction_count=int((c!=0).sum()),
                     opt_c_count=int((cs!=0).sum()),omega=avg(o),opt_omega=avg(os),
                     sign_reversal=avg(d*ds<0),omega_changed=avg(o!=os),
                     action_diff=None,max_residual_diff=None,paths_diff=None)
            if tag!="fit":
                direct,split,resid=[forecasts[tag,x][ix] for x in ("direct","split","residual")]
                row.update(action_diff=avg((direct>0)!=(split>0)),
                           max_residual_diff=float(abs(split-resid).max()),
                           paths_diff=sum(runs[tag,"split",i]!=runs[tag,"direct",i] for i in range(48)))
            stats.append(row)
    write(out/"steps.csv",stats)
    examples=[]
    for rawcase in load(raw/"main.jsonl.xz"):
        cell=rawcase["design"]["cell"]
        for key,(ids,mass,m,d,c,o,ds,cs,os) in rawcase["labels"].items():
            if not key.endswith(":"):
                continue
            check(F(m)+F(c)-F(o)==F(d),"arithmetic")
            i=ids[0]
            dev=rawcase["base"][0]["case"]["requests"][0]["tasks"][0]["compatible_node_ids"][0]
            examples.append(dict(cell=cell,binding=rawcase["design"]["kind"],device=dev,
                                 matching=i//4 if dev=="E" else 3-i//4,prob=float(F(mass)),
                                 local=float(F(m)),d=float(F(d)),omega=float(F(o)),
                                 opt_d=float(F(ds)),opt_omega=float(F(os))))
    write(out/"first.csv",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("raw","scores","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    audit(a.raw,a.scores,a.out)
