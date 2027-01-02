"""Equal-depth weighted regression controls for fixed continuation labels."""
from fractions import Fraction as F
from dataclasses import dataclass
import numpy as np

from .complex_probe import features, load
from .cost_labels import CFG
from .entities import check

ARMS = ("direct","split","residual","omega_only","raw_direct","no_history")
TARGETS = {"direct":(0,), "split":(1,2), "residual":(3,), "omega_only":(2,),
           "raw_direct":(0,), "no_history":(1,2)}


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    cell: np.ndarray
    step: np.ndarray
    names: list
    worlds: list
    index: dict
    keys: list


def dataset(path):
    X,Y,W,I,S,worlds,keys=[],[],[],[],[],[],[]
    index={}
    for raw in load(path):
        cell=raw["design"]["cell"]
        check(cell==len(worlds),"ordering")
        worlds.append((raw["design"]["kind"],list(map(lambda p:float(F(p)),raw["probabilities"])),
                       [b["tree"]["leaves"] for b in raw["base"]],raw["stats"]))
        for key,(ids,mass,m,d,c,o,ds,cs,os) in raw["labels"].items():
            prefix=key.split(":")[1]
            k=len(prefix)
            f=features(raw,ids[0],prefix,True)
            for i in ids:
                index[cell,i,prefix]=len(X)
            keys.append((cell,key))
            X.append(list(f.values()))
            m,d,c,o,ds,cs,os=map(F,(m,d,c,o,ds,cs,os))
            check(d==m+c-o and ds==m+cs-os and float(m)==f["gain"],"target")
            Y.append(list(map(float,(d,c,o,d-m,ds,cs,os))))
            W.append(float(F(mass)/(5*2**k)))
            I.append(cell)
            S.append(k)
    check(len(worlds)==48 and len(index)==48*31*16,"incomplete")
    check(np.allclose(np.bincount(I,W),1),"state mass")
    return Dataset(np.array(X),np.array(Y),np.array(W),np.array(I),np.array(S),
                   list(f),worlds,index,keys)


def columns(names,arm):
    exclude = {"raw_direct":{"gain","damage","risk"},"no_history":{"matching_marks"}}
    return [j for j,k in enumerate(names) if k not in exclude.get(arm,set())]


def train(data, selection, arm):
    """One CART partition for every arm. Minimize sum of output squared errors."""
    x=data.x
    w=data.weight
    y=data.y[:,TARGETS[arm]]
    ids=np.flatnonzero(np.isin(data.cell,selection))
    allowed=columns(data.names,arm)
    def grow(idx,depth):
        a=w[idx]
        b=a[:,None]*y[idx]
        mass=a.sum()
        total=b.sum(axis=0)
        leaf={"prediction":(total/mass).tolist()}
        if depth==CFG["depth"] or np.ptp(y[idx],axis=0).max()<1.e-12:
            return leaf
        best=np.sum(total*total)/mass
        split=None
        for j in allowed:
            order=np.argsort(x[idx,j],kind="stable")
            rows=idx[order]
            z=x[rows,j]
            cuts=np.flatnonzero(z[1:]>z[:-1])
            if not cuts.size:
                continue
            _,starts=np.unique(data.cell[rows],return_index=True)
            _,ends=np.unique(data.cell[rows[::-1]],return_index=True)
            m=CFG["min_cells"]-1
            if len(starts)<=m:
                continue
            cuts=cuts[(cuts>=np.sort(starts)[m]) & (cuts<len(z)-1-np.sort(ends)[m])]
            if not cuts.size:
                continue
            lw=np.cumsum(a[order])[cuts]
            ly=np.cumsum(b[order],axis=0)[cuts]
            score=(ly**2).sum(axis=1)/lw+((total-ly)**2).sum(axis=1)/(mass-lw)
            at=int(np.argmax(score))
            if score[at]>best+1.e-10:
                k=cuts[at]
                best=score[at]
                threshold=(z[k]+z[k+1])/2
                if threshold>=z[k+1]:
                    threshold=z[k]
                split=(j, float(threshold),rows[:k+1],rows[k+1:])
        if split is None:
            return leaf
        j,t,l,r=split
        return {"j":j,"feature":data.names[j],"cut":t,"left":grow(l,depth+1),"right":grow(r,depth+1)}
    return grow(ids,0)


def infer(model,data,arm):
    pred=np.empty((len(data.x),len(TARGETS[arm])))
    def visit(node,ids):
        if "prediction" in node:
            pred[ids]=node["prediction"]
        else:
            j=node["j"]
            check(data.names[j]==node["feature"],"schema")
            low=data.x[ids,j]<=node["cut"]
            visit(node["left"],ids[low])
            visit(node["right"],ids[~low])
    visit(model,np.arange(len(pred)))
    m=data.x[:,data.names.index("gain")]
    if arm in ("direct","raw_direct"):
        d=pred[:,0]
    elif arm=="residual":
        d=m+pred[:,0]
    elif arm=="omega_only":
        d=m-pred[:,0]
    else:
        d=m+pred[:,0]-pred[:,1]
    return np.where(abs(d)<1.e-12,0.,d),pred


def subsets():
    for draw in range(CFG["draws"]):
        g=np.random.default_rng([CFG["seed"],CFG["namespace"],2,draw])
        parts=[g.permutation(12)+12*j for j in range(4)]
        for n in CFG["fit_sizes"]:
            if n<48 or not draw:
                yield n,draw,sorted(int(i) for part in parts for i in part[:n//4])


def closed_loop(data,cell,d):
    _,prob,leaves,_=data.worlds[cell]
    paths=[]
    rate=0.
    for i,p in enumerate(prob):
        path=""
        for _ in range(5):
            idx=data.index[cell,i,path]
            path += str(int(d[idx]>0))
        rate+=p*leaves[i%4][path]/5
        paths.append(path)
    return rate,paths
