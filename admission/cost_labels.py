"""Exact conditional opportunity costs. Offline label builder, never a policy input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import json
import lzma
from pathlib import Path

import numpy as np
import yaml

from .complex_probe import features, load, values
from .complex_scene import CFG as BASE, designs, evaluate
from .entities import AdmissionDecision, Instance, check
from .gap_tree import visible
from .simulator import Simulator

CFG = yaml.safe_load(Path("configs/admission/cost.yaml").read_text())
FIT = Path("results/admission/complex/raw/fit-main.jsonl.xz")


def fresh():
    """Same factorial strata; replace every random field using an unseen namespace."""
    for c in designs("fit"):
        g = np.random.default_rng([CFG["seed"], CFG["namespace"], 1, c["cell"]])
        def noise(x):
            return round(x*float(g.uniform(1-BASE["jitter"],1+BASE["jitter"])),3)
        def draw(name):
            return round(float(g.uniform(*BASE[name])),3)
        yield dict(c,split="cost_holdout",spacing=noise(c["gap"]),urgent=noise(c["slack"]),
                   amplitude=draw("amplitude"),order=int(g.integers(2)),
                   length=[draw("long_s") for _ in range(2)],
                   short=[draw("short_s") for _ in range(3)],dag=int(g.integers(3)))


def terminals(base):
    """Recover per-request outcomes, not just the count stored in the old tree."""
    inst = Instance.from_json(json.dumps(base["case"]))
    order = tuple(r.request_id for r in inst.requests)
    check(len(order)==5 and len(base["tree"]["leaves"])==32,"five-request budget")
    y = {}
    for path, count in base["tree"]["leaves"].items():
        def force(s,r):
            return AdmissionDecision(r.request_id,s.time_s,path[order.index(r.request_id)]=="1",
                                     "offline forced replay","cost")
        sim = Simulator(inst).run(force)
        result = tuple(int(sim.status[i]=="delivered") for i in order)
        check(sum(result)==count and all(t<=int(a) for t,a in zip(result,path)),"terminal mismatch")
        y[path] = result
    return inst,y


def paired(y, prefix, next_action):
    """Same continuation rule. Depend on the branch's own state after the choice."""
    k = len(prefix)+1
    def finish(a):
        path = prefix+a
        while len(path)<5:
            path += str(next_action(path))
        return y[path]
    r,a = finish("0"),finish("1")
    return sum(a)-sum(r), sum(a[:k])-sum(r[:k]), sum(r[k:])-sum(a[k:])


def identify(raw):
    """Average over identical public histories before calculating action labels."""
    inst,ys = zip(*(terminals(b) for b in raw["base"]))
    w = list(map(F,raw["probabilities"]))
    check(sum(w)==1 and len(w)==16,"mass")
    obs = [visible(inst[i%4],i//4) for i in range(16)]
    oracle = values(raw)
    labels = {}
    for k in range(5):
        groups = {}
        for i in range(16):
            groups.setdefault(tuple(obs[i][:k+1]),[]).append(i)
        for num in range(2**k):
            prefix = format(num,"0"+str(k)+"b") if k else ""
            for ids in groups.values():
                mass = sum(w[i] for i in ids)
                x = features(raw,ids[0],prefix,True)
                check(all(features(raw,i,prefix,True)==x for i in ids),"future feature")
                local = F(str(x["gain"]))
                # Independently verify M using the two actually possible supply continuations.
                def row(i):
                    return raw["base"][i%4]["tree"]["rows"][prefix]
                check(sum(w[i]*row(i)["gain"] for i in ids)==mass*local,"bad local forecast")
                if k==4:
                    check(all(row(i)["gain"]==local for i in ids),"last local")
                both = []
                for method in ("greedy","optimal"):
                    sums = [F(),F(),F()]
                    for i in ids:
                        def choose(path):
                            if method=="greedy":
                                return raw["base"][i%4]["tree"]["rows"][path]["choices"]["greedy"]
                            q0,q1=oracle[i,path]
                            return int(q1>q0)
                        z = paired(ys[i%4],prefix,choose)
                        for j,t in enumerate(z):
                            sums[j] += w[i]*t
                    d,l,omega = (s/mass for s in sums)
                    correction = l-local
                    check(d==local+correction-omega,"identity")
                    check(k!=4 or (correction==omega==0),"terminal identity")
                    if method=="optimal":
                        check(all(d==5*(oracle[i,prefix][1]-oracle[i,prefix][0]) for i in ids),
                              "optimal recurrence")
                    both.extend(map(str,(d,correction,omega)))
                key = str(ids[0])+":"+prefix
                labels[key] = [ids,str(mass),str(local),*both]
    check(sum(len(v[0]) for v in labels.values())==31*16,"world coverage")
    raw["outcomes"] = ys
    raw["labels"] = labels
    return raw


def worker(job):
    return identify(job if isinstance(job,dict) else evaluate(job)[0])


def make(out,workers):
    out.mkdir(parents=True)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        for tag in ("fit","main","loose"):
            jobs = list(load(FIT)) if tag=="fit" else [(c,tag) for c in fresh()]
            check(len(jobs)==48,"cell count")
            n=0
            with lzma.open(out/(tag+".jsonl.xz"),"wt",preset=2) as fp:
                for r in pool.map(worker,jobs):
                    for b in r["base"]:
                        if tag=="fit":
                            seen.add(b["digest"])
                        else:
                            check(b["digest"] not in seen,"fit collision")
                    print(json.dumps(r,separators=(",",":"),allow_nan=False),file=fp)
                    n+=len(r["labels"])
            print(tag,len(jobs),"cells",n,"conditional pairs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    make(args.out,args.workers)
