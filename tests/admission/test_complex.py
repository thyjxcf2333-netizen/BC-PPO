"""Guard the finite law, no-gate contract, observation cutoffs and probe separation."""
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace
import pytest

from admission.complex_scene import (designs,stream,prior,predict,visible,CFG,evaluate,
                                     supply,DEVICES,compare,build)
from admission.complex_probe import learn,infer,features,values,train
from admission.complex_audit import mixed
from admission.gap import feasible,ALL


def test_history_law():
    w = {(mode,h):prior(mode,h,F(4,5)) for mode,h in product(range(2),range(4))}
    assert sum(w.values())*2==1
    for h in range(4):
        assert w[1,h]/w[0,h]==F(4)**(2*h-3)


def test_matched_designs_independent_parameters():
    a,b = [list(designs(split)) for split in CFG["splits"]]
    assert len(a)==len(b)==48 and a==list(designs("fit"))
    for x,y in zip(a,b):
        assert x["length"]!=y["length"] and x["kind"]==y["kind"]
        assert x["spacing"]!=y["spacing"] or x["urgent"]!=y["urgent"]


def test_no_statistical_veto():
    assert feasible(dict(flags=list(ALL)),"open")
    assert not feasible(dict(flags=["g"]),"C")


@pytest.mark.parametrize("idx,counts",[(0,[1,1,1]),(12,[1,1,2]),(24,[1,1,1]),(36,[2,2,2])])
def test_compatibility_and_nonanticipation(idx,counts):
    c = list(designs("fit"))[idx]
    a,b = (stream(c,m,1) for m in range(2))
    assert visible(a,0)[:2]==visible(b,0)[:2]
    assert (a==b)==(idx==36)
    bindings = [r.tasks[0].compatible_node_ids for r in a.requests]
    assert list(map(len,bindings[2:]))==counts
    assert (bindings[2]!=bindings[4])==(idx in (12,24))
    assert all(len(r.tasks)==4 and r.output_ids==("3",) for r in a.requests)
    assert {bindings[0][0],bindings[1][0]}==set(DEVICES)


def test_supply_filter_does_not_reveal_sign():
    changes=supply(0.2,1)
    s=SimpleNamespace(time_s=0.25,nodes=changes[0].nodes,history=changes[:1])
    paths=predict(0.2,s,12,1)
    assert len(paths)==32 and len(set(paths))==2
    assert sum(p[1:]==changes[1:] for p in paths)==16
    s=SimpleNamespace(time_s=1,nodes=changes[1].nodes,history=changes[:2])
    assert set(predict(0.2,s,12,2))=={changes[1:]}
    with pytest.raises(ValueError,match="supply prefix"):
        predict(0.1,s,12,2)


def test_uninformative_history_and_exact_leaf_count():
    c=list(designs("fit"))[36]
    base,_ = build(c,"main")
    for _,_,tree in base:
        assert len(tree.leaves)==32 and len(tree.rows)==31
        assert all(feasible(r,"open") for r in tree.rows.values())
    result,_,_=compare(base)
    assert result["history"]==0 and result["online"]==result["null"]


def test_early_features_agree_across_regimes():
    c=next(designs("fit"))
    a,b = [evaluate((c,k))[0] for k in ("main","loose")]
    for path in ("","0","1"):
        assert features(a,0,path,True)==features(b,3,path,True)
        assert features(a,0,path,False)==features(a,15,path,False)
    assert len(values(a))==16*31
    x=features(a,0,"",True)
    assert set(x)=={"service","slack","work","flex","edge","width","speed","old",
                    "risk","damage","gain","matching_marks"}
    assert x["matching_marks"]!=features(a,15,"",True)["matching_marks"]
    known,hidden=mixed(a,b)
    assert known>=hidden


def test_weighted_probe_and_tie():
    rows=[({"x":i},i>2,1,i) for i in range(6)]
    model=learn(rows,["x"])
    assert model["cut"]==2.5
    assert infer(model,{"x":3})==1 and infer(model,{"x":0})==0
    tied=[({"x":0},i>2,1,i) for i in range(6)]
    assert learn(tied,["x"])=={"take":0}


def test_reject_validation_as_training(tmp_path):
    import json
    import lzma
    path=tmp_path/"held.xz"
    with lzma.open(path,"wt") as f:
        print(json.dumps(dict(design=dict(split="holdout"),variant="main")),file=f)
    with pytest.raises(ValueError,match="split"):
        train(path)
