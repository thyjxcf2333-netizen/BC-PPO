from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import yaml

from admission.entities import (AdmissionDecision, CapacityTrace, ComputeNode, ComputeTask,
                                Instance, ServiceRequest)
from admission.generator import cases, synthetic
from admission.metrics import summarize
from admission.observation import Assignment
from admission.scheduler import dispatch
from admission.simulator import Simulator, admit


CFG = yaml.safe_load(Path("configs/admission/e0.yaml").read_text())
SAMPLES = cases(CFG)


def example(name):
    return SAMPLES[name][0]


def fixture(reject):
    def decide(snap, r):
        return replace(admit(snap, r), accepted=r.request_id not in reject)
    return decide


@pytest.mark.parametrize("name,delivered,work", [
    ("unit", 1, 2), ("drop", 0, 1.5), ("chain", 0, 3), ("parallel", 1, 4),
    ("both", 1, 2), ("reject_B", 1, 2), ("reject_A", 1, 2), ("reject_all", 0, 0)])
def test_hand_examples(name, delivered, work):
    case, reject = SAMPLES[name]
    sim = Simulator(case).run(fixture(reject))
    metrics = summarize(case, sim)
    assert metrics["used_cycles"] == work
    assert metrics["on_time_rate"] == delivered/len(case.requests)
    assert metrics["accepted"] == len(case.requests)-len(reject)
    if delivered:
        assert metrics["success_delay_s"] == 2
    if name == "drop":
        assert sim.records["R", "x"].remaining_cycles == .5
        assert metrics["wasted_cycles"] == 1.5 and metrics["timeout"] == 1
    if name == "reject_all":
        assert metrics["admitted_on_time_rate"] is metrics["success_delay_s"] is None
        assert not sim.records and metrics["safe_cycles"] == 2
    if name == "both":
        assert sim.status == {"A": "delivered", "B": "timeout"}


def test_same_arrival_fresh_snapshot():
    snapshots = []
    def policy(obs, request):
        snapshots.append((request.request_id, obs))
        return admit(obs, request)
    sim = Simulator(example("both")).run(policy)
    assert [k for k, _ in snapshots] == ["A", "B"]
    assert not snapshots[0][1].tasks
    assert [(v.key, v.state) for v in snapshots[1][1].tasks] == [(("A", "x"), "ready")]
    assert [e["kind"] for e in sim.events if e["time_s"] == 2][:2] == ["result", "delivered"]


def changed(case, deadline):
    return replace(case, requests=[replace(case.requests[0], deadline_s=deadline)])


def test_no_early_success_inside_old_tolerance():
    assert Simulator(changed(example("unit"), 2-5e-10)).run().status["R"] == "timeout"
    assert Simulator(changed(example("unit"), 2+5e-10)).run().status["R"] == "delivered"


def test_old_finish_invalidated_and_pause_resume():
    case = changed(example("unit"), 6)
    node = case.trace[0].nodes[0]
    trace = [CapacityTrace(t, [replace(node, effective_capacity_cycles_per_s=f,
                                      reserved_capacity_cycles_per_s=r)])
             for t, f, r in [(0, 3, 2), (1, 1, .5), (2, 1, 2), (4, 3, 2)]]
    sim = Simulator(replace(case, trace=trace)).run()
    assert sim.closed["R"] == 4.5
    assert [(r.end_s, r.cycles) for r in sim.ledger if r.kind == "compute" and r.request_id] == [
        (1, 1), (2, .5), (4, 0), (4.5, .5)]
    assert all(0 <= r.allocated_cycles_per_s <= r.capacity_cycles_per_s for r in sim.ledger)


def test_delivery_requires_transit_and_all_results():
    case = example("remote")
    sim = Simulator(case).run()
    assert sim.records["R","y"].start_s == 4
    assert sim.records["R","y"].finish_s == 6
    assert sim.closed["R"] == 7
    assert summarize(case, sim)["transferred_bytes"] == 3
    late = changed(case, 6.5)
    sim = Simulator(late).run()
    assert sim.status["R"] == "timeout" and not sim.records["R","y"].delivered
    assert summarize(late, sim)["wasted_cycles"] == 4
    assert summarize(late, sim)["transferred_bytes"] == 2.5


def test_partial_transfer_resumes_after_link_change():
    case = changed(example("remote"), 9)
    a, b = case.trace[0].nodes
    down = replace(b, reachable=False)
    sim = Simulator(replace(case, trace=[case.trace[0], CapacityTrace(3, [a, down]),
                                        CapacityTrace(5, [a, b])])).run()
    assert sim.records["R","y"].start_s == 6 and sim.closed["R"] == 9
    assert sum(r.transferred_bytes for r in sim.ledger if r.start_s == 3) == 0


def test_local_edge_free_and_external_input_latency():
    base = example("remote")
    x, y = base.requests[0].tasks
    a, b = base.trace[0].nodes
    x = replace(x, input_bytes=1)
    y = replace(y, compatible_node_ids=("A",), output_bytes=0)
    case = Instance(1, [ServiceRequest("R", 0, 6, (x, y), ("y",))],
                    [CapacityTrace(0, (replace(a, latency_s=1), b))])
    sim = Simulator(case).run()
    assert sim.records["R","x"].start_s == 2 and sim.closed["R"] == 6
    assert summarize(case, sim)["transferred_bytes"] == 1


def test_invalid_feedback_blocks_descendants():
    sim = Simulator(example("invalid")).run()
    assert sim.status["R"] == "failed" and not sim.records["R","x"].valid
    assert sim.records["R","y"].start_s is None and sim.records["R","y"].state == "failed"
    assert not any(e["kind"] == "transfer_started" for e in sim.events)


def test_manager_or_no_compatible_node():
    case = example("unit")
    manager = ComputeNode("A", "manager", 999)
    case = replace(case, trace=[CapacityTrace(0, [manager])])
    sim = Simulator(case).run()
    assert sim.status["R"] == "timeout" and sim.records["R","x"].start_s is None
    assert summarize(case, sim)["total_utilization"] is None
    with pytest.raises(ValueError, match="illegal"):
        Simulator(case).run(scheduler=lambda s: [Assignment("R", "x", "A")] if s.tasks else [])
    task = ComputeTask("x", (), 2, ())
    req = ServiceRequest("R", 0, 2, (task,), ("x",))
    assert Simulator(replace(example("unit"), requests=[req])).run().status["R"] == "timeout"


def test_wait_for_reachability_and_start_on_update():
    case = changed(example("unit"), 4)
    a = case.trace[0].nodes[0]
    sim = Simulator(replace(case, trace=[CapacityTrace(0, [replace(a, reachable=False)]),
                                        CapacityTrace(1, [a])])).run()
    assert sim.records["R","x"].start_s == 1 and sim.closed["R"] == 3


def test_atomic_assignment_and_bad_decision():
    sim = Simulator(example("unit"))
    with pytest.raises(ValueError, match="assignment"):
        sim.run(scheduler=lambda obs: dispatch(obs)*2)
    assert sim.records["R","x"].state == "ready" and not sim.queues["A"]
    with pytest.raises(ValueError, match="invalid admission"):
        Simulator(example("unit")).run(lambda s,r: AdmissionDecision("wrong", 0, True, "test", "1"))


def test_eft_waiting_and_tie_break():
    case = example("parallel")
    req = case.requests[0]
    tasks = [replace(t, compatible_node_ids=("B","A")) for t in req.tasks]
    sim = Simulator(replace(case, requests=[replace(req, tasks=tasks)])).run()
    assert [sim.records["R",k].node_id for k in ("x","y")] == ["A","B"]


def test_eft_accounts_for_output_delivery():
    case = changed(example("unit"), 5)
    x = ComputeTask("x", (), 2, ("A","B"), output_bytes=1)
    req = replace(case.requests[0], tasks=(x,))
    nodes = [ComputeNode("A","device",10,link_bytes_per_s=.1), ComputeNode("B","edge",1)]
    sim = Simulator(Instance(1, (req,), (CapacityTrace(0,nodes),))).run()
    assert sim.records["R","x"].node_id == "B" and sim.closed["R"] == 3


def test_actual_state_invisible_before_observation():
    base = example("unit")
    future = ServiceRequest("later", .5, 4, base.requests[0].tasks, ("x",))
    modified = replace(example("drop"), requests=(base.requests[0], future), invalid_results=(("R","x"),))
    seen = []
    def policy(s, r):
        if r.request_id == "R":
            seen.append((s, r))
        return admit(s,r)
    first_actions = []
    def reference(s):
        if s.time_s == 0:
            first_actions.append((s, dispatch(s)))
        return dispatch(s)
    for case in (base, modified):
        Simulator(case).run(policy, reference)
    assert seen[0] == seen[1] and first_actions[0] == first_actions[1]
    assert len(seen[0][0].history) == 1 and not hasattr(seen[0][0], "requests")
    with pytest.raises(FrozenInstanceError):
        seen[0][0].nodes[0].reachable = False


def test_window_and_empty_denominator():
    with pytest.raises(ValueError):
        replace(example("unit"), requests=[replace(example("unit").requests[0], arrival_s=1)])
    case = replace(example("unit"), requests=())
    assert summarize(case, Simulator(case).run())["on_time_rate"] is None


def test_input_integrity():
    with pytest.raises(ValueError):
        ComputeTask("a", ["x"], 1, ["A"])
    with pytest.raises(ValueError):
        ComputeTask("a", (), 0, ["A"])
    with pytest.raises(ValueError):
        ServiceRequest("r",0,1,[ComputeTask("x",("x",),1,["A"],edge_bytes=(1,))],["x"])
    with pytest.raises(ValueError):
        replace(example("unit"), requests=example("unit").requests*2)
    with pytest.raises(ValueError):
        ComputeNode("cloud", "cloud", 1)


def test_serialized_replay_reproduces_state_and_ledger():
    case = synthetic(CFG)
    assert case.to_json() == synthetic(CFG).to_json()
    assert case != synthetic(dict(CFG, seed=43))
    restored = Instance.from_json(case.to_json())
    one, two = Simulator(case).run(), Simulator(restored).run()
    assert (one.events, one.ledger, one.records, one.status) == (two.events, two.ledger, two.records, two.status)
    assert summarize(case, one) == summarize(restored, two)
    assert all(not r.node_id == "M" or r.cycles == 0 for r in one.ledger)
