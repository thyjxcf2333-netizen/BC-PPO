from dataclasses import replace
from fractions import Fraction
import pytest

from admission.continuation import resume, outcome
from admission.entities import (CapacityTrace, ComputeNode, ComputeTask,
                                Instance, ServiceRequest)
from admission.risk import Limits, RiskPolicy, upper, summarize_pairs
from admission.rolling import generate, model
from admission.simulator import Simulator, admit

A = ComputeNode("D", "device", 1)
TRACE = (CapacityTrace(0, (A,)),)
LIMITS = Limits(32, .05, .35, .2, .45, 5000)


def request(rid, at, deadline, work, **kwargs):
    return ServiceRequest(rid, at, deadline, [ComputeTask("t", (), work, ["D"], **kwargs)], ["t"])


def capture(case, delay=0):
    values = []
    def save(s, r):
        values.append(s)
        return admit(s, r)
    sim = Simulator(case, release_delay_s=delay).run(save)
    return values[-1], sim


def test_non_cancelling_harm_and_gain():
    pairs = [({"n":0, "i":1}, {"n":1, "i":0}),
             ({"n":0, "i":0}, {"n":1, "i":1}),
             ({"n":0, "i":1}, {"n":0, "i":1}),
             ({"n":0, "i":0}, {"n":1, "i":0})]
    r = summarize_pairs("n", ["i"], pairs, replace(LIMITS, samples=4))
    old = r["incumbents"]["i"]
    assert r["q_new"]["estimate"] == .25 and r["delta_u"] == .75
    assert old["q0"]["estimate"] == old["q1"]["estimate"] == .5
    assert old["g"]["estimate"] == .25 and "insufficient_K" in r["reasons"]
    with pytest.raises(ValueError):
        summarize_pairs("n", ["i"], [({"n":1,"i":1}, {"n":0,"i":0})]*32, LIMITS)


def test_bounds_reachability_and_warning():
    assert upper(0,32,.05) == pytest.approx(1-.05**(1/32))
    assert upper(32,32,.05) == 1
    assert upper(1,2,.05) == pytest.approx(.95**.5)
    assert LIMITS.minimum_k(5) == 26
    assert upper(0,26,.05/16) <= .2 < upper(0,25,.05/16)
    bad = summarize_pairs("n", ["i"], [({"n":0,"i":0},{"n":1,"i":0})]*32, LIMITS)
    assert bad["reasons"] == ["q0:i", "q1:i"]


def test_same_time_actual_harm_no_side_effects():
    i, n = request("i", 0, 3, 3), request("n", 0, 1, 1)
    case = Instance(1, [i,n], TRACE)
    seen = []
    def trial(s, r):
        if r == n:
            before = hash(s)
            a, b = (outcome(s, r, TRACE, flag) for flag in [False, True])
            assert hash(s) == before
            assert a == {"i":1,"n":0} and b == {"i":0,"n":1}
            seen.append(summarize_pairs("n", ["i"], [(a,b)]*32, LIMITS))
        return admit(s, r)
    sim = Simulator(case).run(trial)
    ref = Simulator(case).run()
    assert sim.events == ref.events and sim.records == ref.records and sim.ledger == ref.ledger
    assert seen[0]["delta_u"] == 0 and seen[0]["incumbents"]["i"]["g"]["estimate"] == 1
    assert seen[0]["reasons"] == ["g:i", "q1:i", "nonpositive_gain"]


@pytest.mark.parametrize("at", [.125, .75, 2.5, 4, 5.25])
@pytest.mark.parametrize("delay", [0, .25])
def test_inflight_matches_uninterrupted(at, delay):
    node = replace(A, latency_s=.5)
    trace = (CapacityTrace(0,(node,)),)
    first = request("i",0,6+delay,1,input_bytes=2,output_bytes=2)
    n = request("n",at,10,1)
    s, ref = capture(Instance(7,[first,n],trace),delay)
    replay = resume(s,n,[CapacityTrace(at,(node,))],True)
    assert replay.status == ref.status and replay.closed == ref.closed
    assert replay.records == ref.records and ref.closed["i"] == 6+delay
    if at == 4:
        assert s.transfers[0].kind == "delivery" and s.tasks[0].result_version == 1


def test_exact_residual_and_pause():
    trace = TRACE + (CapacityTrace(1,(replace(A,reachable=False),)),CapacityTrace(2,(A,)))
    n = request("n",1.5,6,1)
    s, ref = capture(Instance(3,[request("a",0,4,3),n],trace))
    assert s.tasks[0].remaining_exact == Fraction(2)
    path = [CapacityTrace(1.5,s.nodes),trace[-1]]
    assert resume(s,n,path,True).closed == ref.closed == {"a":4, "n":5}
    with pytest.raises(ValueError):
        resume(s,n,TRACE,False)


def test_release_at_deadline_never_extends_it():
    sim = Simulator(Instance(1,[request("n",0,1,1)],TRACE),release_delay_s=1).run()
    assert sim.status["n"] == "timeout" and sim.closed["n"] == 1
    assert all(row.cycles == 0 for row in sim.ledger)


@pytest.mark.parametrize("regime", ["low","independent"])
def test_future_invisible_and_replay(regime):
    cfg = dict(jobs=6, jitter_fraction=.15, slack_s=[5,7,6])
    case = generate(cfg, regime, 1.2, 2)
    assert case == generate(cfg,regime,1.2,2)
    first = case.requests[0]
    past = tuple(x for x in case.trace if x.time_s <= first.arrival_s)
    short = Instance(2,[first],past,[(first.request_id,"0")])
    s, _ = capture(short)
    assert s.history == past and len(past) < len(case.trace)
    policy = RiskPolicy(model(regime),LIMITS,2)
    sim = Simulator(case).run(policy)
    assert s == policy.records[0]["snapshot"]
    copy = RiskPolicy(model(regime),LIMITS,2)
    assert copy(s,first) == sim.decisions[0]
    assert copy.records[0] == policy.records[0]
    for row in policy.records:
        horizon = max([row["candidate"].deadline_s]+[t.deadline_s for t in row["snapshot"].tasks])
        assert all(path[0].time_s == row["time"] and path[-1].time_s < horizon <= path[-1].time_s+1
                   for path in row["paths"])
    with pytest.raises(ValueError):
        copy(replace(s, history=case.trace),first)


def test_capacity_identity_and_corrupted_ledger():
    from admission.stage_c import shared_capacity
    from admission.metrics import summarize
    cfg = dict(jobs=6, jitter_fraction=.15, slack_s=[5,7,6])
    case = generate(cfg,"independent",.4,7)
    a = Simulator(case).run()
    b = Simulator(case).run(RiskPolicy(model("independent"),LIMITS,7))
    assert a.events != b.events
    value = shared_capacity(case, a, b)
    assert value == pytest.approx(summarize(case,a)["safe_cycles"])
    b.ledger = [r for r in b.ledger if r.node_id != "D"]
    with pytest.raises(ValueError, match="ledger disagrees"):
        shared_capacity(case, a, b)


def test_over_budget_fails_closed():
    class Fixed:
        def predict(self,*args):
            return [TRACE]*32, {}
    n = request("n",0,1,1)
    s, _ = capture(Instance(1,[n],TRACE))
    assert RiskPolicy(Fixed(),LIMITS,0)(s,n).accepted
    d = RiskPolicy(Fixed(),replace(LIMITS,budget_ms=.000001),0)(s,n)
    assert not d.accepted and d.reason == "budget"
