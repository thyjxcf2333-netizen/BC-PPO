"""Small E0 fixtures only. Supply reports are exogenous, never predicted."""
from dataclasses import replace
from numpy.random import SeedSequence, default_rng

from .entities import ComputeNode, ComputeTask, ServiceRequest, CapacityTrace, Instance, check


def synthetic(cfg):
    def stream(code, *key):
        return default_rng(SeedSequence([cfg["seed"], 100, 0, code], spawn_key=key))

    device, edge, manager = (ComputeNode(**n) for n in cfg["synthetic_nodes"])
    trace = []
    for row in cfg["reports"]:
        a = replace(device, effective_capacity_cycles_per_s=row["device_cycles_per_s"])
        b = replace(edge, effective_capacity_cycles_per_s=row["edge_cycles_per_s"],
                    reachable=row["edge_reachable"])
        trace.append(CapacityTrace(row["time_s"], (a, b, manager)))
    window = cfg["arrival_window_s"]
    arrivals = sorted(stream(1).uniform(0, window, cfg["fixture_count"]))
    requests = []
    # Chain, fork-join and a mixed dependency pattern. All data are synthetic.
    graphs = [((), (0,), (1,), (2,)), ((), (0,), (0,), (1, 2)), ((), (), (0,), (1, 2))]
    for i, arrival in enumerate(arrivals):
        tasks = []
        for j, parents in enumerate(graphs[i % 3]):
            work = int(stream(2, i, j).integers(1, 7))
            data = stream(3, i, j)
            options = ((device.node_id,), (edge.node_id,), (device.node_id, edge.node_id))
            legal = options[int(stream(4, i, j).integers(3))]
            tasks.append(ComputeTask(str(j), tuple(map(str, parents)), work, legal,
                                     int(data.integers(1, 5)) if not parents else 0,
                                     2 if j == 3 else 0, tuple(int(data.integers(1, 6)) for _ in parents)))
        requests.append(ServiceRequest(f"R{i}", float(arrival), float(arrival)+cfg["relative_deadline_s"],
                                       tasks, ("3",)))
    return Instance(window, requests, trace)


def cases(cfg):
    check(cfg["decision_delay_s"] == 0 and cfg["node_execution"] == "single_non_migrating_fifo"
          and cfg["transfer"] == "independent_concurrent_full_rate_no_shared_queue"
          and cfg["deadline"] == "deliver_then_expire" and cfg["time"] == "exact_decimal_rational"
          and cfg["resource_window"] == "zero_to_max_of_window_and_last_deadline", "unsupported E0 model")
    a, b = ComputeNode("A", "device", 1), ComputeNode("B", "edge", 1)
    x = ComputeTask("x", (), 2, ("A",))
    y = ComputeTask("y", (), 2, ("B",))
    one = ServiceRequest("R", 0, 2, [x], ["x"])
    unit = Instance(1, [one], [CapacityTrace(0, [a])])
    drop = replace(unit, trace=(*unit.trace, CapacityTrace(1, [ComputeNode("A", "device", .5)])))
    serial = replace(y, predecessors=("x",), edge_bytes=(0,))
    chain = Instance(1, [ServiceRequest("R", 0, 3, [x, serial], ["y"])], [CapacityTrace(0, [a, b])])
    parallel = replace(chain, requests=[ServiceRequest("R", 0, 3, [x, y], ["x", "y"])])
    two = replace(unit, requests=[replace(one, request_id=k) for k in ("B", "A")])
    data = replace(serial, edge_bytes=(2,), output_bytes=1)
    remote = replace(chain, requests=[ServiceRequest("R", 0, 7, [x, data], ["y"])])
    return {"unit": (unit, ()), "drop": (drop, ()), "chain": (chain, ()),
            "parallel": (parallel, ()), "both": (two, ()), "reject_B": (two, ("B",)),
            "reject_A": (two, ("A",)), "reject_all": (two, ("A", "B")),
            "remote": (remote, ()), "invalid": (replace(remote, invalid_results=(("R", "x"),)), ()),
            "synthetic": (synthetic(cfg), ())}
