from fractions import Fraction as F
from itertools import product

import pytest

from admission.entities import CapacityTrace, ComputeNode, ComputeTask, Instance, ServiceRequest
from admission.gap import (LIMIT, MASKS, RULES, expand, feasible, follow,
                           hindsight, path_metrics, solve, trace)
from admission.gap_tree import cells, evaluate, forecast, instance, visible


def toy(urgent):
    def req(key, at, due, work):
        return ServiceRequest(key, at, due, (ComputeTask("0", (), work, ("D",)),), ("0",))
    d = 3 if urgent else 6
    return Instance(2, (req("A",0,4,4), req("B",1,d,1), req("C",1,d,1)),
                    (CapacityTrace(0,(ComputeNode("D","device",1),)),))


def constant(s,d,k):
    return ((CapacityTrace(s.time_s,s.nodes),),)*LIMIT.samples


def pair():
    return [expand(toy(u),constant,{},[]) for u in (0,1)]


def test_closed_form_and_explicit_nonanticipation():
    trees = pair()*2
    obs = [visible(toy(u),s) for s,u in product(range(2), repeat=2)]
    w = [F(x,10) for x in (4,1,1,4)]
    v, q = solve(trees,w,obs,"C")
    blind, _ = solve(trees,w,[visible(toy(u),None) for u in (0,1)]*2,"C")
    assert v == F(23,30) and blind == F(2,3)
    assert q[0,""] == q[1,""] and q[0,""][1] == F(13,15)
    assert q[2,""] == q[3,""] and q[2,""][1] == F(7,15)
    assert sum(p*hindsight(t,"C")/3 for p,t in zip(w,trees)) == F(5,6)
    for method in RULES:
        losses = [trace(t,i,q,"C",method)[1] for i,t in enumerate(trees)]
        assert sum(p*l for p,l in zip(w,losses)) == v-blind


def test_strict_gate_and_deadline_equality():
    late, urgent = pair()
    assert len(urgent.leaves) == 8 and len(urgent.rows) == 7
    assert late.leaves["111"] == 3 and urgent.leaves["011"] == 2
    assert not feasible(urgent.rows["1"], "C")
    assert feasible(urgent.rows["1"], "damage")
    assert path_metrics(urgent,"C",follow(urgent,"C","greedy"))["delivered"] == 1


@pytest.mark.parametrize("flag",["g","q0","q1","nonpositive_gain","candidate_risk"])
def test_individual_ablation(flag):
    row = {"flags":[flag]}
    assert not feasible(row, "C") and feasible(row,"drop_"+flag)
    assert feasible(row,"damage") == (flag!="g")
    assert feasible(row,"damage_post") == (flag not in ("g","q1"))
    assert all(not feasible({"flags":["budget"]},g) for g in MASKS)


def test_job_budget_and_bad_probabilities():
    with pytest.raises(ValueError, match="budget"):
        expand(toy(1),constant,{},[],2)
    with pytest.raises(ValueError, match="weights"):
        solve(pair(),[F(1), F(1)], [(),()],"damage")


def test_changed_future_at_equal_history():
    c = list(cells())[8]
    a, b = instance(c,1,1,1), instance(c,1,1,-1)
    # Both supply futures remain hidden through the last request at t=2.
    assert visible(a,1) == visible(b,1)
    def pred(s,d,k):
        return forecast(c,s,d,k)
    t,u = (expand(case,pred,{},[]) for case in (a,b))
    for path in t.rows:
        assert t.rows[path]["stats"] == u.rows[path]["stats"]
        assert t.rows[path]["choices"] == u.rows[path]["choices"]
    assert t.leaves != u.leaves


def test_no_signal_and_regret():
    rows,raw,_ = evaluate(list(cells())[8])
    for r in rows:
        assert r["loss"] == pytest.approx(r["online"]-r["rate"])
        if r["accuracy"] == 0.5:
            assert r["history"] == 0
    assert len(raw["base"]) == 8 and len(rows) == len(MASKS)*8


def test_reject_hidden_choice_leak():
    trees = pair()
    trees[0].rows[""]["choices"]["greedy"] = 0
    with pytest.raises(ValueError, match="leakage"):
        solve(trees,[F(1,2)]*2,[visible(toy(u),None) for u in range(2)],"damage")


def test_method_definitions_are_distinct():
    # Total rate 2, but a single 3-cycle task cannot split across two nodes.
    task = ComputeTask("0", (), 3, ("D","E"))
    job = ServiceRequest("A", 0, 2, (task,), ("0",))
    def nodes(rate):
        return (ComputeNode("D","device",rate), ComputeNode("E","edge",rate))
    case = Instance(1, (job,), (CapacityTrace(0,nodes(1)),))
    def recovery(s,d,k):
        return ((CapacityTrace(0,s.nodes), CapacityTrace(1,nodes(2))),)*LIMIT.samples
    flat = expand(case,constant,{},[]).rows[""]["choices"]
    recovered = expand(case,recovery,{},[]).rows[""]["choices"]
    assert flat == dict(threshold=1, eft=0, greedy=0)
    assert recovered == dict(threshold=1, eft=0, greedy=1)
