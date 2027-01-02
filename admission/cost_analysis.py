"""Blinded fit, closed-loop evaluation and stratified paired intervals."""
import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from .cost_labels import CFG, FIT
from .cost_tree import ARMS, dataset, subsets, train, infer, closed_loop
from .e1 import write, filehash
from .entities import check


def fit(src,out):
    data=dataset(src/"fit.jsonl.xz")
    models=[]
    for n,draw,selected in subsets():
        ids=np.isin(data.cell,selected)
        avg=[]
        for k in range(5):
            here=ids & (data.step==k)
            avg.append(float(np.average(data.y[here,2],weights=data.weight[here])))
        items={arm:train(data,selected,arm) for arm in ARMS}
        models.append(dict(n=n,draw=draw,cells=selected,means=avg,models=items))
        print("fitted",n,draw,flush=True)
    (out/"models.json").write_text(json.dumps(models,sort_keys=True,allow_nan=False))


def metrics(a,cell,d,p,arm,means):
    rate,paths=closed_loop(a,cell,d)
    ids=np.flatnonzero(a.cell==cell)
    t=a.y[ids]
    y=t[:,0]
    v=d[ids]
    w=a.weight[ids]
    early=a.step[ids]<2
    def avg(x,b=None):
        if b is None:
            return float(np.average(x,weights=w))
        return float(np.average(x[b],weights=w[b])) if b.any() else None
    def err(x):
        return float(np.sqrt(avg(x**2)))
    check(rate<=a.worlds[cell][3]["online"]+1.e-10,"online bound")
    reg=np.where((v>0)!=(y>0),abs(y),0.)
    o=p[ids,-1] if arm in ("split","no_history","omega_only") else None
    c=p[ids,0] if arm in ("split","no_history") else None
    prior=np.array(means)[a.step[ids]]
    return dict(rate=rate,mae=avg(abs(v-y)),rmse=err(v-y),early=avg(abs(v-y),early),
                accuracy=avg((v>0)==(y>0),y!=0),loss=avg(reg),
                omega_mae=avg(abs(o-t[:,2])) if o is not None else None,
                omega_prior=avg(abs(prior-t[:,2])),omega_early=avg(abs(o-t[:,2]),early)
                if o is not None else None,omega_prior_early=avg(abs(prior-t[:,2]),early),
                c_mae=avg(abs(c-t[:,1])) if c is not None else None),paths


def label_summary(a,tag):
    results=[]
    m=a.x[:,a.names.index("gain")]
    for k in range(-1,5):
        ids=(a.step==k) if k!=-1 else a.step>=0
        def avg(x):
            return float(np.average(x[ids],weights=a.weight[ids]))
        for offset,label in ((0,"greedy"),(4,"optimal")):
            d,c,o=a.y[:,offset:offset+3].T
            results.append(dict(tag=tag,step=k+1,ref=label,contexts=int(ids.sum()),
                        c_nonzero=avg(c!=0),c_abs=avg(abs(c)),c_count=int((c[ids]!=0).sum()),
                        omega_nonzero=avg(o!=0),omega_mean=avg(o),omega_abs=avg(abs(o)),
                        omega_negative=avg(o<0),reversal=avg(m*d<0),
                        c_switch=avg((m-o>0)!=(d>0)),direct_abs=avg(abs(d))))
    return results


def summarize(rows,out):
    rng=np.random.default_rng([CFG["seed"],CFG["namespace"],3])
    sel=np.concatenate([rng.integers(12,size=(CFG["bootstrap"],12))+12*k for k in range(4)],axis=1)
    def ci(vec):
        lo,hi=np.percentile(vec[sel].mean(1),[2.5,97.5])
        return float(lo),float(hi)
    results=[]
    for tag in ("main","loose"):
        for n in CFG["fit_sizes"]+["low"]:
            def vec(arm,key):
                rr=[r for r in rows if r["tag"]==tag and r["arm"]==arm and
                    (r["n"]<48 if n=="low" else r["n"]==n)]
                v=[r[key] for r in rr]
                if v[0] is None:
                    return None
                check(len(v)%48==0,"cell shape")
                return np.array(v).reshape(-1,48).mean(0)
            for arm in ARMS:
                keys=("rate","mae","rmse","early","accuracy","loss","omega_mae","omega_prior",
                      "omega_early","omega_prior_early","c_mae")
                stats={}
                for key in keys:
                    v=vec(arm,key)
                    stats[key]=None if v is None else float(v.mean())
                diff=100*(vec(arm,"rate")-vec("direct","rate"))
                err=vec("direct","mae")-vec(arm,"mae")
                gain=vec("split","rate")-vec(arm,"rate")
                lo,hi=ci(diff)
                el,eh=ci(err)
                gl,gh=ci(100*gain)
                results.append(dict(tag=tag,n=n,arm=arm,**stats,pp=float(diff.mean()),
                            lo=lo,hi=hi,mae_reduction=float(err.mean()),el=el,eh=eh,
                            wins=int((diff>1e-9).sum()),losses=int((diff < -1e-9).sum()),
                            split_minus_arm=float(100*gain.mean()),gl=gl,gh=gh))
                if n==48:
                    print(tag,arm,"rate %.4f MAE %.4f early %.4f vs direct %.3f [%.3f,%.3f]"%
                          (stats["rate"],stats["mae"],stats["early"],diff.mean(),lo,hi))
    write(out/"summary.csv",results)


def analyze(src,out):
    out.mkdir(parents=True)
    fit(src,out)
    models=json.loads((out/"models.json").read_text())
    rows,labels,refs=[],[],[]
    with lzma.open(out/"predictions.jsonl.xz","wt",preset=2) as f:
        for tag in ("main","loose"):
            a=dataset(src/(tag+".jsonl.xz"))
            labels+=label_summary(a,tag)
            for cell, (kind,_,_,s) in enumerate(a.worlds):
                refs.append(dict(tag=tag,cell=cell,kind=kind,
                                 **{k:s[k] for k in ("threshold","eft","greedy","online","blind")}))
            for item in models:
                for arm in ARMS:
                    d,p=infer(item["models"][arm],a,arm)
                    for cell in range(48):
                        row,paths=metrics(a,cell,d,p,arm,item["means"])
                        rows.append(dict(tag=tag,cell=cell,kind=a.worlds[cell][0],n=item["n"],
                                         draw=item["draw"],arm=arm,**row,paths=" ".join(paths)))
                    if item["n"]==48:
                        print(json.dumps(dict(tag=tag,arm=arm,d=d.tolist(),p=p.tolist()),
                                         separators=(",",":"),allow_nan=False),file=f)
    write(out/"scores.csv",rows)
    write(out/"labels.csv",labels)
    write(out/"reference.csv",refs)
    summarize(rows,out)
    sources=[*Path("admission").glob("*.py"),*Path("configs/admission").glob("*.yaml"),
             *src.glob("*.xz"),FIT,*out.glob("*")]
    (out/"sha256.json").write_text(json.dumps({p.name:filehash(p) for p in sorted(sources)},sort_keys=True,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    analyze(a.input,a.out)
