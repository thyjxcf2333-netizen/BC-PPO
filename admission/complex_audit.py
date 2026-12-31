"""Post-hoc information audit; do not refit either model or change any scenarios."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from statistics import mean

from .complex_probe import features, infer, load, values
from .complex_scene import visible
from .gap import Tree, solve, RULES
from .e1 import write
from .entities import check, Instance


def mixed(a,b):
    """The first two decisions cannot see the future time pressure regime."""
    worlds, probs, observations = [],[],[]
    for raw in (a,b):
        for i,p in enumerate(raw["probabilities"]):
            base = raw["base"][i%4]
            obs = visible(Instance.from_json(json.dumps(base["case"])), i//4)
            observations.append(obs)
            worlds.append(Tree(**base["tree"]))
            probs.append(F(p)/2)
    check(all(x[:2]==y[:2] and x[2]!=y[2] for x,y in zip(observations[:16],observations[16:])),
          "mixed information")
    value,t = solve(worlds,probs,observations,"open")
    check(all(t[i,""]==t[i+16,""] for i in range(16)),"nonanticipation")
    known = (a["stats"]["online"]+b["stats"]["online"])/2
    check(known>=float(value)-1e-12,"regime bound")
    return known,float(value)


def audit(root,analysis,out):
    out.mkdir(parents=True)
    model = json.loads((analysis/"probes.json").read_text())["signal"]
    stages,summary,examples = [],[],[]
    for a,b in zip(load(root/"holdout-main.jsonl.xz"),load(root/"holdout-loose.jsonl.xz"),strict=True):
        c = a["design"]
        check(c==b["design"],"paired controls")
        known,pooled = mixed(a,b)
        costs = [F() for j in range(5)]
        qa = values(a)
        policy = a["stats"]["best"]
        counter = set()
        for i,p in enumerate(map(F,a["probabilities"])):
            tree = a["base"][i%4]["tree"]
            prefix = ""
            for k in range(5):
                x,y = qa[i,prefix]
                act = tree["rows"][prefix]["choices"][policy]
                costs[k] += p*(max(x,y)-(x,y)[act])
                if k<2:
                    check(features(a,i,prefix,True)==features(b,i,prefix,True),"shared inputs")
                if k==0:
                    counter.add((x>y)-(x<y))
                    if i%4==0:
                        f = features(a,i,"",True)
                        examples.append(dict(cell=c["cell"],kind=c["kind"],marks=f["matching_marks"],
                               work=f["work"],service=f["service"],gain=f["gain"],edge=f["edge"],
                               q_reject=float(x),q_accept=float(y),rule=act,signal=infer(model,f)))
                prefix += str(act)
        check(abs(float(sum(costs))-a["stats"]["gap"])<1e-11,"accounting")
        stages.append(dict(cell=c["cell"],kind=c["kind"],first_reversal=int({-1,1}<=counter),
                           **{"loss"+str(j+1):float(d) for j,d in enumerate(costs)}))
        rates = {m:(a["stats"][m]+b["stats"][m])/2 for m in RULES}
        summary.append(dict(cell=c["cell"],known=known,hidden=pooled,price=known-pooled,
                            best=max(rates.values())))
    write(out/"loss.csv",stages)
    write(out/"roots.csv",examples)
    write(out/"mixture.csv",summary)
    print("first action reversals",sum(r["first_reversal"] for r in stages))
    for group in (stages,summary):
        print({k:mean(r[k] for r in group) for k in group[0] if k not in ("cell","kind")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("input","analysis","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    audit(a.input,a.analysis,a.out)
