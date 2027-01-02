from fractions import Fraction as F
import json
import lzma

import numpy as np
import pytest

from admission.cost_labels import FIT, fresh, paired, identify
from admission.cost_tree import columns, subsets, train, infer, Dataset
from admission.entities import (AdmissionDecision,CapacityTrace,ComputeNode,ComputeTask,
                                ServiceRequest,Instance)
from admission.simulator import Simulator


def example():
    with lzma.open(FIT,"rt") as f:
        return json.loads(next(f))


def test_group_weights_and_oracle():
    r=identify(example())
    assert sum(len(v[0]) for v in r["labels"].values())==16*31
    for k in range(5):
        rows=[v for key,v in r["labels"].items() if len(key.split(":")[1])==k]
        assert sum(F(v[1]) for v in rows)==2**k
        for ids,mass,m,d,c,o,ds,cs,os in rows:
            assert F(d)==F(m)+F(c)-F(o)
            assert F(ds)==F(m)+F(cs)-F(os)
            if k==4:
                assert all(F(v)==0 for v in (c,o,cs,os))


def test_hidden_field_cannot_change_features():
    raw=example()
    raw["base"][1]["tree"]["rows"][""]["stats"]["delta_u"]=-99
    with pytest.raises(ValueError,match="feature"):
        identify(raw)


def test_wrong_oracle_or_terminal_rejected():
    r=example()
    r["values"][0][2]="-33"
    with pytest.raises(ValueError,match="recurrence"):
        identify(r)
    r=example()
    r["base"][0]["tree"]["leaves"]["00000"]=5
    with pytest.raises(ValueError,match="terminal"):
        identify(r)


def test_correction_is_not_forced_zero():
    # A's second stage waits behind a later arrival already queued on the only node.
    def task(t,parent=()):
        return ComputeTask(t,parent,1,("D",),edge_bytes=(0,)*len(parent))
    first=ServiceRequest("A",0,2,(task("a"),task("b",("a",))),("b",))
    rest=[ServiceRequest(str(i),t,t+3,(task("x"),),("x",)) for i,t in enumerate((.5,5,10,15))]
    trace=[CapacityTrace(0,(ComputeNode("D","device",1),))]
    def run(jobs,accept):
        def rule(s,r):
            return AdmissionDecision(r.request_id,s.time_s,r!=first or accept,"test","1")
        sim=Simulator(Instance(16,jobs,trace)).run(rule)
        return tuple(int(sim.status[r.request_id]=="delivered") for r in jobs)
    m=sum(run([first],True))-sum(run([first],False))
    y={str(a)+"1111":run([first]+rest,bool(a)) for a in (0,1)}
    d,l,o=paired(y,"",lambda path:1)
    assert (m,d,l-m,o)==(1,0,-1,0)


def test_signed_opportunity_and_different_followup():
    y={"01000":(0,1,0,0,0),"10111":(1,0,1,1,1)}
    def pi(path):
        return int("01000".startswith(path+"1") or "10111".startswith(path+"1"))
    assert paired(y,"",pi)==(3,1,-2)


def test_nesting_and_stratification():
    ss=list(subsets())
    assert len(ss)==16 and list(fresh())==list(fresh())
    for n,draw,cells in ss:
        assert all(sum(i//12==k for i in cells)==n//4 for k in range(4))
        for m,j,other in ss:
            if m>n and j==draw:
                assert set(cells)<set(other)


def test_input_and_budget_parity():
    names=["gain","risk","damage","work","matching_marks"]
    assert columns(names,"split")==columns(names,"direct")==list(range(5))
    assert columns(names,"raw_direct")==[3,4]
    assert columns(names,"no_history")==[0,1,2,3]


def test_split_and_residual_equivalence_when_c_zero():
    x=np.ones((12,2))
    x[:,1]=np.arange(12)
    o=(x[:,1]>5).astype(float)*2
    y=np.column_stack((1-o,o*0,o,-o))
    a=Dataset(x,y,np.ones(12),np.arange(12),np.zeros(12),["gain","work"],[],{},[])
    for arm in ("direct","split","residual","omega_only"):
        pred,_=infer(train(a,list(range(12)),arm),a,arm)
        assert np.allclose(pred,1-o)
