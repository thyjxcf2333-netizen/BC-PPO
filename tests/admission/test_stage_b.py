from dataclasses import replace
import numpy as np
import pytest

from admission.e1 import read_config, play, rates, forecast_batch, evaluate
from admission.e1_cases import build
from admission.entities import ComputeNode, CapacityTrace, ComputeTask, ServiceRequest, Instance
from admission.feasibility import inspect_path
from admission.simulator import Simulator
from admission.supply import Forecaster, METHODS, draw, EVALUATION, CALIBRATION

CFG = read_config()


@pytest.mark.parametrize("block", [0, 1, 6, 9])
def test_matched_windows(block):
    arrays = []
    for condition in ("constant","low_var","independent","correlated"):
        case = build(CFG, condition, block)
        assert case.to_json() == build(CFG, condition, block).to_json()
        a = rates(case.trace[10:])
        assert np.allclose(a.mean(0), [3, 5])
        assert np.allclose(a.std(0), np.array([3,5])*CFG["amplitudes"][
            "low" if condition == "low_var" else condition])
        arrays.append(a)
    assert np.allclose(arrays[2][:,0], arrays[3][:,0])
    assert build(CFG, "correlated", block).requests == build(CFG, "constant", block).requests


def test_distinct_streams_and_dependence():
    x = [draw(CFG,"independent",CALIBRATION,i,1) for i in range(100)]
    y = [draw(CFG,"correlated",CALIBRATION,i,1) for i in range(100)]
    assert x != [draw(CFG,"independent",EVALUATION,i,1) for i in range(100)]
    assert np.corrcoef(np.reshape(y,(-1,2)).T)[0,1] > .5
    assert abs(np.corrcoef(np.reshape(x,(-1,2)).T)[0,1]) < .3
    a = np.array(x)[:,:,0]
    assert np.mean(a[:,1:] == a[:,:-1]) > .5


def test_structure_and_data_change_one_factor():
    for a,b in (("chain","fork"), ("fork","mixed"), ("light_data","heavy_data"),
                ("independent","restricted")):
        first, second = (build(CFG, name, 0) for name in (a,b))
        assert first.trace == second.trace
        for u,v in zip(first.requests,second.requests,strict=True):
            assert [t.work_cycles for t in u.tasks] == [t.work_cycles for t in v.tasks]
            assert sum(t.work_cycles for t in u.tasks) == 16
            for x,y in zip(u.tasks,v.tasks,strict=True):
                if a == "light_data":
                    assert replace(x, edge_bytes=y.edge_bytes) == y
                elif a == "independent":
                    assert replace(x, compatible_node_ids=y.compatible_node_ids) == y
                else:
                    assert not any(x.edge_bytes+y.edge_bytes)
                    assert replace(x, predecessors=y.predecessors, edge_bytes=y.edge_bytes) == y


@pytest.mark.parametrize("method", METHODS)
def test_future_hidden_and_no_mutation(method):
    case = build(CFG, "independent", 2)
    changed = replace(case, trace=case.trace[:11]+build(CFG,"constant",2).trace[11:])
    s, _ = play(case)
    other, _ = play(changed)
    assert s == other and len(s.history) == 11
    model = Forecaster(CFG, "independent")
    paths = model.predict(s,20,method,2)
    assert paths == model.predict(other,20,method,2)
    assert all(p[0] == s.history[-1] and len(p) == 10 and p[-1].time_s == 19 for p in paths)
    assert len(paths) == (32 if method == "joint" else 1)
    if method == "joint":
        assert len(set(paths)) > 1
    if method == "persistence":
        assert np.allclose(rates(paths[0]), rates(paths[0])[0])
    if method == "history":
        assert np.allclose(rates(paths[0])[1:], rates(s.history).mean(0))
    with pytest.raises(ValueError):
        model.predict(replace(s,history=case.trace),20,method,2)
    assert s == other


def test_constant_forecast_is_exact():
    case = build(CFG,"constant",3)
    s, sim = play(case)
    for m in METHODS:
        risks, _ = forecast_batch(Forecaster(CFG, "constant"), s, m, 3)
        assert list(risks) == [int(sim.status[r.request_id]!="delivered") for r in case.requests]


A = ComputeNode("a","device",1)
B = ComputeNode("b","edge",1)
X = ComputeTask("x",(),2,("a",))
R = ServiceRequest("R",0,2,(X,),("x",))
PATH = (CapacityTrace(0,(A,B)),)


def test_deadline_equality_and_subset_overload_not_individual():
    assert not inspect_path([R],PATH).flagged
    r2 = replace(R,request_id="S")
    proof = inspect_path([R,r2],PATH)
    assert proof.capacity == ((2,("a",),4,2),)
    assert not proof.critical
    assert list(Simulator(Instance(1,(R,r2),PATH)).run().status.values()).count("delivered") == 1


def test_critical_chain_and_mandatory_transfer():
    y = ComputeTask("y",("x",),2,("b",),edge_bytes=(2,))
    chain = ServiceRequest("R",0,5,(X,y),("y",))
    proof = inspect_path([chain],PATH)
    assert proof.critical == (("R",6,5),) and not proof.capacity
    assert not inspect_path([replace(chain,deadline_s=6)],PATH).flagged
    local = replace(chain,tasks=(X,replace(y,compatible_node_ids=("a",))))
    assert not inspect_path([local],PATH).flagged


def test_partial_work_and_zero_supply():
    case = Instance(1,[R],(PATH[0],CapacityTrace(1,(A,B))))
    views = []
    from admission.scheduler import dispatch
    def observe(s):
        if s.time_s == 1:
            views.append(s)
        return dispatch(s)
    Simulator(case).run(scheduler=observe)
    assert views[0].tasks[0].remaining_cycles == 1
    assert not inspect_path([R],case.trace[1:],views[0]).flagged
    outage = (CapacityTrace(1,(replace(A,reachable=False),B)),)
    assert inspect_path([R],outage,views[0]).flagged


def test_dynamic_integral_and_no_unsafe_pruning():
    intermittent = (PATH[0],CapacityTrace(1,(replace(A,reserved_capacity_cycles_per_s=1),B)))
    proof = inspect_path([R],intermittent)
    assert proof.capacity == ((2,("a",),2,1),)
    assert not proof.critical
    # A pass is not a guarantee: the optimistic bound ignores positive latency.
    task = replace(X, output_bytes=1)
    r = replace(R, tasks=[task], deadline_s=3)
    trace = (CapacityTrace(0,[replace(A,latency_s=1)]),)
    assert not inspect_path([r],trace).flagged
    assert Simulator(Instance(1,[r],trace)).run().status["R"] == "timeout"


@pytest.mark.parametrize("name", list(CFG["conditions"]))
def test_all_cases_simulated_even_if_flagged(name):
    case = build(CFG,name,0)
    r, outcomes, scores, _ = evaluate((name,0,case.to_json()))
    assert r["false_alarm"] == r["wrong_ids"] == 0
    assert len(outcomes) == r["jobs"] and len(scores) == 3
    assert all(0 <= x["brier"] <= 1 for x in scores)
    if name in ("heavy_load","unreachable"):
        assert r["capacity_flag"] and r["any_failure"]
