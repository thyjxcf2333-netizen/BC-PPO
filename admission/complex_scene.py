"""Five-request synthetic pressure test. No PPO, no risk gate, no future features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import lzma
from math import comb
from pathlib import Path

import numpy as np
import yaml

from .entities import CapacityTrace, ComputeTask, Instance, ServiceRequest, check
from .gap import LIMIT, RULES, expand, solve, trace
from .gap_tree import NODES, visible
from .e1_cases import GRAPHS
from .supply import report

CFG = yaml.safe_load(Path("configs/admission/complex.yaml").read_text())
DEVICES = ("D", "E")
RATE = {"D":3, "E":5}


def designs(split):
    grid = product(CFG["binding"], CFG["spacing_s"], CFG["urgent_slack_s"], range(CFG["replicates"]))
    for i, (kind, gap, slack, rep) in enumerate(grid):
        gen = np.random.default_rng([CFG["seed"],CFG["namespace"],CFG["splits"][split],i])
        def draw(key):
            return round(float(gen.uniform(*CFG[key])),3)
        def noise(x):
            return round(x*float(gen.uniform(1-CFG["jitter"],1+CFG["jitter"])),3)
        yield dict(split=split,cell=i,kind=kind,gap=gap,slack=slack,rep=rep,
                   spacing=noise(gap),urgent=noise(slack),amplitude=draw("amplitude"),
                   order=int(gen.integers(2)),length=[draw("long_s") for _ in range(2)],
                   short=[draw("short_s") for _ in range(3)],dag=int(gen.integers(3)))


def request(j, at, slack, binding, amount, topology):
    # An indivisible large kernel followed by three dependent stages.
    # Short requests can also require a fork/join or two-source merge.
    graph = GRAPHS["chain"] if j < 2 else tuple(GRAPHS.values())[topology]
    shares = (0.86,0.04,0.06,0.04) if j < 2 else (0.25,0.20,0.30,0.25)
    tasks = tuple(ComputeTask(str(k),tuple(map(str, pred)),round(amount*shares[k],7),
                              binding,int(k==0),int(k==3),(1,)*len(pred))
                  for k,pred in enumerate(graph))
    return ServiceRequest(f"J{j}",at,round(at+slack,5),tasks,("3",))


def supply(amp, sign):
    return (CapacityTrace(0,NODES), report(1,NODES,(1+sign*amp,)*2),
            report(3,NODES,(1+sign*amp/2,)*2))


def stream(c, mode, sign, variant="main"):
    jobs = []
    for j in range(2):
        dev = DEVICES[c["order"] ^ j]
        jobs.append(request(j,j/4,12,(dev,),RATE[dev]*c["length"][j],0))
    for j in range(3):
        flex = c["kind"]=="flexible" or (c["kind"]=="hybrid" and j==2)
        idx = 1-mode if c["kind"]=="split" and j==2 else mode
        dev = DEVICES[idx]
        binding = DEVICES if flex else (dev,)
        work = (4 if flex else RATE[dev])*c["short"][j]
        at = round(1+j*(4 if variant=="loose" else c["spacing"]),4)
        slack = 10 if variant=="loose" else c["urgent"]
        jobs.append(request(j+2,at,slack,binding,work,(j+c["dag"])%3))
    amp = 0 if variant=="flat" else c["amplitude"]
    return Instance(at+1,jobs,supply(amp,sign))


def predict(amp, snap, deadline, k):
    # Exact 50:50 quadrature over signs until the first report. From then on
    # the sign is visible and the decaying continuation is deterministic.
    pool = [p for p in (supply(amp,-1),supply(amp,1))
            if tuple(z for z in p if z.time_s<=snap.time_s)==snap.history]
    check(pool and LIMIT.samples%len(pool)==0,"supply prefix")
    return tuple((CapacityTrace(snap.time_s,snap.nodes),)+
                 tuple(z for z in p if snap.time_s<z.time_s<deadline)
                 for p in pool)*(LIMIT.samples//len(pool))


def prior(mode, count, hit):
    # Count is sufficient for the three independent historical device marks.
    p = hit if mode else 1-hit
    return comb(3,count)*p**count*(1-p)**(3-count)/4  # 2 modes x 2 supply signs


def build(c,variant):
    amp = 0 if variant=="flat" else c["amplitude"]
    data, cache, times = [], {}, []
    for mode,sign in product(range(2),(-1,1)):
        case = stream(c,mode,sign,variant)
        tree = expand(case,lambda s,d,k:predict(amp,s,d,k),cache,times,max_jobs=5)
        data.append((mode,case,tree))
    return data,times


def copies(data, hit):
    rows = [(count,mode,x,t) for count in range(4) for mode,x,t in data]
    weights = [prior(mode,count,hit) for count,mode,_,_ in rows]
    return rows,weights


def compare(data):
    worlds,w = copies(data,F(str(CFG["history_match"])))
    trees = [t for _,_,_,t in worlds]
    obs = [visible(x,h) for h,_,x,_ in worlds]
    hidden = [visible(x,None) for _,_,x,_ in worlds]
    v,table = solve(trees,w,obs,"open")
    blind,_ = solve(trees,w,hidden,"open")
    null,_ = solve(trees,copies(data,F(1,2))[1],obs,"open")
    check(v>=blind and null==blind,"signal control")
    upper = sum(p*max(t.leaves.values())/t.n for p,t in zip(w,trees))
    check(v<=upper, "information ordering")
    policies = {}
    for method in (*RULES,"optimal"):
        reward = loss = errors = accepted = F()
        for i,t in enumerate(trees):
            path, gap, mistakes, _ = trace(t,i,table,"open",method)
            reward += w[i]*t.leaves[path]/t.n
            accepted += w[i]*path.count("1")/t.n
            loss += w[i]*gap
            errors += w[i]*mistakes/t.n
        check(reward+loss==v and (reward==v if method=="optimal" else reward<=blind),
              "regret identity")
        policies[method] = dict(rate=float(reward),error=float(errors),accepted=float(accepted))
    best = max(RULES,key=lambda m:policies[m]["rate"])
    stats = dict(online=float(v),blind=float(blind),null=float(null),offline=float(upper),
                 history=float(v-blind),best=best,**{m:policies[m]["rate"] for m in RULES},
                 error=policies[best]["error"],gap=round(float(v)-policies[best]["rate"],12))
    return stats,policies,table


def evaluate(job):
    c,variant = job
    base,times = build(c,variant)
    stats,policies,table = compare(base)
    worlds,w = copies(base,F(str(CFG["history_match"])))
    bundle = [dict(mode=m,case=json.loads(x.to_json()),digest=sha256(x.to_json().encode()).hexdigest(),
                   tree=asdict(t)) for m,x,t in base]
    q = [[i,path,str(a),str(b)] for (i,path),(a,b,_) in table.items()]
    return dict(design=c,variant=variant,base=bundle,stats=stats,policies=policies,
                probabilities=list(map(str,w)),values=q), max(times)


def main(out,workers):
    out.mkdir(parents=True)
    for split in CFG["splits"]:
        variants = ("main",) if split=="fit" else ("main","flat","loose")
        for variant in variants:
            name = split+"-"+variant
            jobs = [(c,variant) for c in designs(split)]
            peak = 0
            with ProcessPoolExecutor(workers) as pool, lzma.open(out/(name+".jsonl.xz"),"wt",preset=2) as f:
                for i,(raw,timing) in enumerate(pool.map(evaluate,jobs)):
                    peak = max(peak,timing)
                    print(json.dumps(raw,separators=(",",":"),allow_nan=False),file=f)
                    if (i+1)%12==0:
                        print(name,i+1,"of",len(jobs),flush=True)
            print(name,"max local computation (ms)",peak,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    main(args.out,args.workers)
