"""Resume only visible work. No reference to the plant, future arrivals or faults."""
from .entities import (AdmissionDecision, ExecutionRecord, Instance, ServiceRequest,
                       check, exact)
from .events import calendar
from .scheduler import dispatch
from .simulator import Simulator, _Transfer


def active(snapshot):
    groups = {}
    for v in snapshot.tasks:
        groups.setdefault(v.request_id, []).append(v)
    return tuple(ServiceRequest(rid, views[0].arrival_s, views[0].deadline_s,
                                [v.task for v in views], [v.task.task_id for v in views if v.output])
                 for rid, views in sorted(groups.items()))


def resume(s, candidate, path, accept):
    """path[0] is the current report, stamped at the decision time."""
    check(candidate.arrival_s == s.time_s == path[0].time_s and
          sorted(path[0].nodes, key=lambda x: x.node_id) == list(s.nodes), "cutoff mismatch")
    check(s.history and s.history[-1].time_s <= s.time_s, "future observation")
    jobs = active(s) + (candidate,)
    trace = s.history + tuple(path[1:])
    instance = Instance(max(r.deadline_s for r in jobs), jobs, trace)
    sim = Simulator(instance, release_delay_s=s.release_delay)
    sim.now = exact(s.time_s)
    sim.nodes = {n.node_id: n for n in s.nodes}
    sim.queues = {node: list(q) for node, q in s.queues}
    sim.history = list(s.history)
    sim.feedback = list(s.feedback)
    sim.transfers = [_Transfer(t.key, t.kind, t.ends, t.remaining, t.latency) for t in s.transfers]
    for v in s.tasks:
        sim.status[v.request_id] = "accepted"
        sim.records[v.key] = ExecutionRecord(*v.key, v.remaining_exact, v.attempt_id, v.node_id,
                                              v.state, v.start_s, v.finish_s, v.result_version,
                                              v.valid, v.delivered)
    check(sim.snapshot() == s, "lossy snapshot restoration")
    sim._used = True
    sim._arrive(candidate.request_id, lambda obs, r: AdmissionDecision(
        r.request_id, obs.time_s, accept, "paired branch", "C"))
    sim._dispatch(dispatch)

    def remaining():
        for time, batch in calendar(instance, sim.horizon, s.release_delay):
            if time > sim.now:
                yield time, batch

    return sim._execute(remaining(), None, dispatch)


def outcome(s, candidate, path, accept):
    sim = resume(s, candidate, path, accept)
    return {rid: int(state == "delivered") for rid, state in sim.status.items()}
