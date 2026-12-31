"""Diagnostic supervised probe. No PPO, no training from the holdout or its labels."""
import argparse
import json
import lzma
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
import numpy as np

from .complex_scene import CFG, RULES
from .e1 import write, filehash
from .entities import check


def vector(job, nodes, stats, h):
    """Whitelist. The history variable is an earlier count, not the future mode."""
    task = job["tasks"]
    binding = task[0]["compatible_node_ids"]
    speeds = [n["effective_capacity_cycles_per_s"] - n["reserved_capacity_cycles_per_s"]
              for n in nodes if n["node_id"] in binding and n["reachable"]]
    work = sum(t["work_cycles"] for t in task)
    old = list(stats["incumbents"].values())
    x = dict(service=work/max(speeds),slack=job["deadline_s"]-job["arrival_s"],
             work=work,flex=int(len(binding)>1),edge=int(binding==["E"]),
             width=sum(not t["predecessors"] for t in task),
             speed=max(speeds),old=len(old),risk=stats["q_new"]["estimate"],
             damage=sum(a["g"]["estimate"] for a in old),gain=stats["delta_u"])
    if h is not None:
        x["matching_marks"] = h if binding==["E"] else 3-h if binding==["D"] else 1.5
    return x


def features(raw,i,path,history):
    base = raw["base"][i%4]
    job = base["case"]["requests"][len(path)]
    reports = [r for r in base["case"]["trace"] if r["time_s"]<=job["arrival_s"]]
    return vector(job,reports[-1]["nodes"],base["tree"]["rows"][path]["stats"],
                  i//4 if history else None)


def values(raw):
    return {(i,path):(F(a),F(b)) for i,path,a,b in raw["values"]}


def load(src):
    with lzma.open(src,"rt") as f:
        for line in f:
            yield json.loads(line)


def learn(rows,names):
    """Weighted Gini, ties broken by schema order and then lowest threshold."""
    x = np.array([[a[k] for k in names] for a,y,w,c in rows])
    labels = np.array([y for a,y,w,c in rows])
    weights = np.array([w for a,y,w,c in rows])
    cells = np.array([c for a,y,w,c in rows])
    def grow(ids,depth):
        w,y = weights[ids],labels[ids]
        total = w.sum()
        pos = w@y
        leaf = dict(take=int(pos>0.5*total))
        if depth==CFG["depth"] or np.all(y==y[0]):
            return leaf
        best = pos**2/total
        split = None
        for j,name in enumerate(names):
            ind = np.argsort(x[ids,j],kind="stable")
            ordered = ids[ind]
            z = x[ordered,j]
            cuts = np.flatnonzero(z[:-1]<z[1:])
            if not len(cuts):
                continue
            # Require distinct fitted scenario cells, not merely repeated leaves.
            _,first = np.unique(cells[ordered],return_index=True)
            _,last = np.unique(cells[ordered[::-1]],return_index=True)
            if len(first)<CFG["min_leaf_cells"]:
                continue
            m = CFG["min_leaf_cells"]-1
            cuts = cuts[(cuts>=np.sort(first)[m]) & (cuts<len(z)-1-np.sort(last)[m])]
            if not len(cuts):
                continue
            left = np.cumsum(w[ind])[cuts]
            left_pos = np.cumsum((w*y)[ind])[cuts]
            right = np.cumsum(w[ind][::-1])[len(z)-2-cuts]
            right_pos = np.cumsum((w*y)[ind][::-1])[len(z)-2-cuts]
            score = left_pos**2/left + right_pos**2/right
            at = int(np.argmax(score))
            if score[at] > best+1.e-12:
                best = score[at]
                k = cuts[at]
                limit = (z[k]+z[k+1])/2
                if limit>=z[k+1]:
                    limit = z[k]
                split = (name,float(limit),ordered[:k+1],ordered[k+1:])
        if split is None:
            return leaf
        name,cut,l,r = split
        return dict(feature=name,cut=cut,left=grow(l,depth+1),right=grow(r,depth+1))
    return grow(np.arange(len(rows)),0)


def infer(model, x):
    while "take" not in model:
        model = model["left"] if x[model["feature"]]<=model["cut"] else model["right"]
    return model["take"]


def train(source):
    rows, seen = [],set()
    for raw in load(source):
        check(raw["design"]["split"]=="fit" and raw["variant"]=="main","split")
        seen.update(b["digest"] for b in raw["base"])
        for (i,path),(a,b) in values(raw).items():
            if a!=b:
                weight = F(raw["probabilities"][i])*abs(b-a)/(2**len(path))
                rows.append((features(raw,i,path,True),int(b>a),float(weight),raw["design"]["cell"]))
    names = list(rows[0][0])
    return dict(signal=learn(rows,names),no_signal=learn(rows,names[:-1])),seen


def run_policy(raw,table,method,models,actions):
    n = 5
    total = errors = strict = lost = accepted = F()
    for i,p in enumerate(map(F,raw["probabilities"])):
        tree = raw["base"][i%4]["tree"]
        path = ""
        for k in range(n):
            a,b = table[i,path]
            row = tree["rows"][path]
            if method in RULES:
                act = row["choices"][method]
            else:
                act = infer(models[method],features(raw,i,path,method=="signal"))
            loss = max(a,b)-(a,b)[act]
            lost += p*loss
            strict += p*int(a!=b)
            errors += p*int(loss>0)
            accepted += p*act
            if actions is not None:
                actions.append([raw["design"]["cell"],method,i,path,act,str(p),str(a),str(b),str(loss)])
            path += str(act)
        total += p*tree["leaves"][path]/n
    check(abs(float(total+lost)-raw["stats"]["online"]) < 1e-12,"closed-loop regret")
    if method in RULES:
        check(float(total)==raw["stats"][method],"baseline mismatch")
    return dict(rate=float(total),loss=float(lost),errors=float(errors),strict=float(strict),
                accepted=float(accepted/n))


def aggregate(rows):
    def avg(k):
        return mean(x[k] for x in rows)
    gap = avg("gap")
    result = {k:avg(k) for k in ("online","blind","offline","history","threshold","eft","greedy",
                                "best_rate","error","gap","signal","no_signal")}
    result["fixed_gap"] = avg("online")-max(avg(k) for k in RULES)
    result["ge10"] = sum(x["gap"]>=CFG["gap"] for x in rows)
    result["cover"] = result["ge10"]/len(rows)
    result["capture"] = (avg("signal")-avg("best_rate"))/gap if gap else None
    for name in ("signal","no_signal"):
        n = avg(name+"_strict")
        result[name+"_accuracy"] = 1-avg(name+"_errors")/n if n else None
    result["cells"] = len(rows)
    result["beat"] = sum(x["signal"]>x["best_rate"]+1e-10 for x in rows)
    result["below"] = sum(x["signal"]<x["best_rate"]-1e-10 for x in rows)
    return result


def analyze(root,out):
    out.mkdir(parents=True)
    fit = root/"fit-main.jsonl.xz"
    models,seen = train(fit)
    # Persist models before opening any holdout outcomes.
    (out/"probes.json").write_text(json.dumps(models,indent=2))
    cells,totals = [],[]
    with lzma.open(out/"actions.jsonl.xz","wt",preset=2) as f:
        for variant in ("main","flat","loose"):
            subset = []
            for raw in load(root/("holdout-"+variant+".jsonl.xz")):
                check(raw["design"]["split"]=="holdout" and raw["variant"]==variant and
                      not any(b["digest"] in seen for b in raw["base"]),"holdout contamination")
                c = raw["design"]
                item = dict(variant=variant,**{k:c[k] for k in ("cell","kind","spacing","urgent","amplitude")},
                            **raw["stats"])
                item["best_rate"] = item[item["best"]]
                q = values(raw)
                actions = [] if variant=="main" else None
                for m in (*RULES,*models):
                    metrics = run_policy(raw,q,m,models,actions)
                    item[m] = metrics.pop("rate")
                    item.update({m+"_"+k:v for k,v in metrics.items()})
                if actions:
                    print(json.dumps(actions,separators=(",",":")),file=f)
                subset.append(item)
            check(len(subset)==48,"coverage")
            cells.extend(subset)
            for label in ("all",*CFG["binding"]):
                group = [r for r in subset if label=="all" or r["kind"]==label]
                totals.append(dict(variant=variant,kind=label,**aggregate(group)))
    write(out/"cells.csv",cells)
    write(out/"summary.csv",totals)
    sources = [*Path("admission").glob("*.py"),*Path("configs/admission").glob("*.yaml"),
               *root.glob("*.xz"),*out.glob("*")]
    (out/"sha256.json").write_text(json.dumps({x.name:filehash(x) for x in sorted(sources)},indent=2))
    print("3 controls checked, no fit/holdout collisions, exact action loss identity verified")
    print(json.dumps(totals[0],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    analyze(a.input,a.out)
