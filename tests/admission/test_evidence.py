import csv
from dataclasses import replace
from pathlib import Path

import pytest
from admission.entities import ComputeNode, ComputeTask, ServiceRequest, CapacityTrace, Instance
from admission.experiments import execute
from admission.metrics import summarize
from admission.simulator import Simulator, admit


def test_completion_expiry_update_arrival_order():
    a = ComputeNode("a", "device", 1)
    r = ServiceRequest("R", 0, 2, [ComputeTask("x", (), 2, ["a"])], ["x"])
    later = replace(r, request_id="S", arrival_s=2, deadline_s=3)
    trace = [CapacityTrace(0, [a]), CapacityTrace(2, [replace(a, effective_capacity_cycles_per_s=2)])]
    def inspect(s, request):
        if request == later:
            assert not s.tasks and s.nodes[0].rate == 2
            assert [f.kind for f in s.feedback] == ["result", "delivered"]
            assert s.feedback[0].valid and s.feedback[0].result_version == 1
        return admit(s, request)
    sim = Simulator(Instance(3, [later, r], trace)).run(inspect)
    assert [e["kind"] for e in sim.events if e["time_s"] == 2] == [
        "result", "delivered", "deadline", "resource_report", "arrival", "accepted",
        "ready", "assigned", "started"]
    assert sim.closed == {"R": 2, "S": 3}


def test_dependency_fan_in_and_reservation():
    a, b, c = [ComputeNode(k, "edge", 1) for k in "abc"]
    tasks = [ComputeTask(t, (), 1, (t,)) for t in "ab"]
    tasks += [ComputeTask("c", ("a","b"), 1, ("c",), edge_bytes=(1,3))]
    r = ServiceRequest("r", 0, 5, tasks, ("c",))
    sim = Simulator(Instance(1, [r], [CapacityTrace(0,[a,b,c])])).run()
    assert sim.records["r","c"].start_s == 4 and sim.closed["r"] == 5
    assert sum(row.transferred_bytes for row in sim.ledger) == 4


def test_deadline_cancels_transfer_and_unblocks_following_request():
    a = ComputeNode("a", "device", 1)
    task = ComputeTask("x", (), 1, ("a",), input_bytes=4)
    r = ServiceRequest("R", 0, 2, [task], ["x"])
    s = ServiceRequest("S", 1, 3, [replace(task, input_bytes=0)], ["x"])
    case = Instance(2, [r,s], [CapacityTrace(0,[a])])
    sim = Simulator(case).run()
    assert sim.status == {"R":"timeout", "S":"delivered"}
    assert sim.records["S","x"].start_s == 2
    assert summarize(case, sim)["transferred_bytes"] == 2


def test_eft_data_locality_beats_remote_rate():
    nodes = [ComputeNode("a","device",1), ComputeNode("b","edge",10)]
    x = ComputeTask("x", (), 1, ("a",))
    y = ComputeTask("y", ("x",), 2, ("a","b"), edge_bytes=(4,))
    case = Instance(1,[ServiceRequest("R",0,3,[x,y],["y"])],[CapacityTrace(0,nodes)])
    sim = Simulator(case).run()
    assert sim.records["R","y"].node_id == "a" and sim.closed["R"] == 3


def test_fixed_resource_window_for_all_outcomes():
    n = ComputeNode("node", "edge", 4, 1)
    r = ServiceRequest("a", 0, 4, [ComputeTask("x", (), 3, ["node"])], ["x"])
    case = Instance(5, [r], [CapacityTrace(0,[n])])
    one = summarize(case, Simulator(case).run())
    none = summarize(case, Simulator(case).run(lambda s,r: replace(admit(s,r),accepted=False)))
    assert one["safe_cycles"] == none["safe_cycles"] == 15
    assert one["useful_utilization"] == .2 and none["used_cycles"] == 0


def test_archived_replay_and_tamper_detection(tmp_path):
    first, second, modified = (tmp_path/k for k in ("one","two","three"))
    cfg = Path("configs/admission/e0.yaml")
    for p in (first, second, modified):
        p.mkdir()
    execute(first, cfg, "0"*40)
    execute(second, cfg, "0"*40, first)
    with (first/"episode_metrics.csv").open() as f:
        rows = {row["case"]:row for row in csv.DictReader(f)}
    assert rows["reject_all"]["admitted_on_time_rate"] == ""
    assert rows["reject_B"]["on_time_rate"] == "0.5"
    (first/"instance-unit.json").write_text("{}")
    with pytest.raises(ValueError, match="damaged"):
        execute(modified, cfg, "0"*40, first)
