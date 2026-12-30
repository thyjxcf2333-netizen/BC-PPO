"""Synthetic simultaneous-release E1 blocks. Work draws are coupled by block."""
from .entities import ServiceRequest, ComputeTask, Instance, check
from .supply import actual, rng, EVALUATION

GRAPHS = {
    "chain": ((), (0,), (1,), (2,)),
    "fork": ((), (0,), (0,), (1, 2)),
    "mixed": ((), (), (0,), (1, 2)),
}


def build(cfg, condition, block):
    spec = dict(cfg["default"], **cfg["conditions"][condition])
    supply = actual(cfg, spec, block)
    t = cfg["step_s"]*cfg["window_steps"]
    jobs = []
    for i in range(spec["jobs"]):
        # Fixed total 16 cycles per job; task sizes differ between blocks.
        amounts = rng(cfg, EVALUATION, block, 100+i).permutation([2, 3, 5, 6])
        kind = tuple(GRAPHS)[i%3] if spec["dag"] == "mix" else spec["dag"]
        tasks = []
        for j, pred in enumerate(GRAPHS[kind]):
            allowed = ("D","E") if spec["binding"] == "flexible" else (("D","E")[(j+i)%2],)
            tasks.append(ComputeTask(str(j), tuple(map(str,pred)), int(amounts[j]), allowed,
                                     int(j == 0), 2 if j == 3 else 0,
                                     (spec["edge_bytes"],)*len(pred)))
        jobs.append(ServiceRequest(f"R{i:02d}", t, 2*t, tasks, ("3",)))
    return Instance(t+cfg["step_s"], jobs, supply)


def visible_batch(snapshot):
    # Reconstruct only the visible simultaneous batch, before any assignment.
    groups = {}
    for v in snapshot.tasks:
        check(v.arrival_s == snapshot.time_s and v.node_id is None and
              v.state in ("ready","pending"), "E1 requires a fresh batch")
        groups.setdefault(v.request_id, []).append(v)
    return tuple(ServiceRequest(rid, vs[0].arrival_s, vs[0].deadline_s,
                                [v.task for v in vs], [v.task.task_id for v in vs if v.output])
                 for rid, vs in sorted(groups.items()))
