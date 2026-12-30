"""Offline plant. Policies and the reference scheduler see only immutable snapshots."""
from dataclasses import dataclass
from fractions import Fraction
from math import inf
from time import perf_counter_ns

from .entities import AdmissionDecision, ExecutionRecord, ResourceLedger, check, exact
from .events import calendar
from .observation import Snapshot, TaskView, Assignment, Feedback, TransferView
from .scheduler import dispatch, inputs, link


@dataclass
class _Transfer:
    key: tuple[str, str]
    kind: str
    ends: tuple[str, ...]
    remaining: Fraction
    latency: Fraction


def admit(snapshot, new_request):
    """E0 fixture only. No risk prediction or optimization."""
    return AdmissionDecision(new_request.request_id, snapshot.time_s, True, "E0 fixture", "fixture-all-1")


class Simulator:
    def __init__(self, instance, *, release_delay_s=0):
        self.release_delay = exact(release_delay_s)
        check(self.release_delay >= 0, "negative release delay")
        self._instance = instance
        self._requests = {r.request_id: r for r in instance.requests}
        self._tasks = {(r.request_id, t.task_id): t for r in instance.requests for t in r.tasks}
        self._faults = set(instance.invalid_results)
        self.horizon = max([exact(instance.window_s)] + [exact(r.deadline_s) for r in instance.requests])
        self.now = Fraction(0)
        self.nodes = {}
        self.queues = {n.node_id: [] for n in instance.trace[0].nodes}
        self.history = []
        self.feedback = []
        self.transfers = []
        self.status = {rid: "pending" for rid in self._requests}
        self.closed = {}
        self.records = {}
        self.decisions = []
        self.decision_ns = []
        self.ledger = []
        self.events = []
        self._used = False

    def _log(self, kind, key=("", ""), **values):
        if kind in ("result", "exception", "failed", "delivered", "timeout", "rejected"):
            self.feedback.append(Feedback(float(self.now), *key, kind, values.get("valid"),
                                          values.get("version", 0), values.get("reason", "")))
        self.events.append(dict(time_s=float(self.now), kind=kind, request_id=key[0],
                                task_id=key[1], **values))

    def _pending_data(self, key):
        return [x for x in self.transfers if x.key == key and x.kind != "delivery"]

    def snapshot(self):
        views = []
        for key, rec in sorted(self.records.items()):
            if self.status[key[0]] != "accepted":
                continue
            r = self._requests[key[0]]
            delay = 0.
            for x in self._pending_data(key):
                speed, _ = link(self.nodes, x.ends)
                delay = max(delay, float(x.latency+x.remaining/speed) if speed else inf)
            views.append(TaskView(key[0], r.arrival_s, r.deadline_s, self._tasks[key],
                                  key[1] in r.output_ids, rec.state, float(rec.remaining_cycles),
                                  rec.node_id, delay, rec.result_version, rec.valid, rec.delivered,
                                  rec.remaining_cycles, rec.attempt_id, rec.start_s, rec.finish_s))
        return Snapshot(float(self.now), tuple(self.nodes[k] for k in sorted(self.nodes)),
                        tuple(views), tuple((k, tuple(q)) for k, q in sorted(self.queues.items())),
                        tuple(self.history), tuple(self.feedback),
                        tuple(TransferView(t.key, t.kind, t.ends, t.remaining, t.latency)
                              for t in self.transfers), self.release_delay)

    def _close(self, rid, outcome):
        self.status[rid] = outcome
        self.closed[rid] = float(self.now)
        for q in self.queues.values():
            q[:] = [key for key in q if key[0] != rid]
        self.transfers[:] = [x for x in self.transfers if x.key[0] != rid]
        for key, rec in self.records.items():
            if key[0] == rid and rec.state != "completed":
                rec.state = outcome
                rec.valid = False
        self._log(outcome, (rid, ""))
        self.ledger.append(ResourceLedger(float(self.now), float(self.now), outcome, request_id=rid))

    def _ready(self):
        for key, rec in self.records.items():
            if rec.state == "pending" and all(self.records[key[0], p].valid
                                               for p in self._tasks[key].predecessors):
                rec.state = "ready"
                self._log("ready", key)

    def _arrive(self, rid, policy):
        r = self._requests[rid]
        self._log("arrival", (rid, ""))
        snap = self.snapshot()
        start = perf_counter_ns()
        decision = policy(snap, r)
        elapsed = perf_counter_ns() - start
        check(isinstance(decision, AdmissionDecision) and decision.request_id == rid and
              decision.time_s == float(self.now) and type(decision.accepted) is bool and
              decision.reason and decision.policy_version, "invalid admission decision")
        self.decisions.append(decision)
        self.decision_ns.append(elapsed)
        if not decision.accepted:
            self._close(rid, "rejected")
            return
        self.status[rid] = "accepted"
        self._log("accepted", (rid, ""))
        for t in r.tasks:
            rec = ExecutionRecord(rid, t.task_id, exact(t.work_cycles))
            if self.release_delay:
                rec.state = "held"
            self.records[rid, t.task_id] = rec
        self._ready()

    def _transfer(self, key, kind, ends, size):
        _, latency = link(self.nodes, ends)
        self.transfers.append(_Transfer(key, kind, ends, exact(size), latency))
        self._log("transfer_started", key, purpose=kind, nodes=ends, size_bytes=size)

    def _dispatch(self, scheduler):
        snap = self.snapshot()
        tasks = {v.key: v for v in snap.tasks}
        plan, seen = [], set()
        for a in scheduler(snap):
            check(isinstance(a, Assignment) and a.key in tasks and a.key not in seen, "invalid assignment")
            t = tasks[a.key]
            check(t.state == "ready" and a.node_id in t.task.compatible_node_ids
                  and self.nodes[a.node_id].rate > 0, "illegal execution node or state")
            dependencies = tuple(inputs(t, a.node_id, tasks))
            check(all(link(self.nodes, ends)[0] > 0 for _, ends, _ in dependencies),
                  "unavailable data path")
            if t.output and t.task.output_bytes:
                check(link(self.nodes, (a.node_id,))[0] > 0, "unavailable output path")
            seen.add(a.key)
            plan.append((a, dependencies))
        for a, dependencies in plan:
            rec = self.records[a.key]
            rec.state, rec.node_id = "queued", a.node_id
            self.queues[a.node_id].append(a.key)
            self._log("assigned", a.key, node_id=a.node_id)
            for kind, ends, size in dependencies:
                self._transfer(a.key, kind, ends, size)
        for rid, queue in self.queues.items():
            if not queue or not self.nodes[rid].rate:
                continue
            key = queue[0]
            rec = self.records[key]
            if rec.state == "queued" and not self._pending_data(key):
                rec.start_s, rec.state = float(self.now), "running"
                self._log("started", key, node_id=rid)

    def _running(self, rid):
        queue = self.queues[rid]
        if queue and self.records[queue[0]].state == "running":
            return self.records[queue[0]]
        return None

    def _next(self, external):
        # Never retain a predicted finish beyond the next change of conditions.
        end = external
        for rid, node in self.nodes.items():
            rec = self._running(rid)
            if rec and node.rate:
                end = min(end, self.now + rec.remaining_cycles/node.rate)
        for x in self.transfers:
            speed, _ = link(self.nodes, x.ends)
            if speed:
                end = min(end, self.now + x.latency + x.remaining/speed)
        return end

    def _advance(self, end):
        dt = end-self.now
        check(dt > 0, "nonpositive interval")
        stamps = float(self.now), float(end)
        for rid, node in sorted(self.nodes.items()):
            rec = self._running(rid)
            rate = node.rate if rec else Fraction(0)
            work = rate*dt
            check(0 <= rate <= node.safe, "unsafe rate")
            if rec:
                check(work <= rec.remaining_cycles, "over-execution")
                rec.remaining_cycles -= work
            self.ledger.append(ResourceLedger(*stamps, "compute", rid, rec.request_id if rec else "",
                               rec.task_id if rec else "", float(node.safe), float(rate), float(work)))
        for x in self.transfers:
            speed, _ = link(self.nodes, x.ends)
            delay = min(x.latency, dt) if speed else Fraction(0)
            sent = (dt-delay)*speed
            check(0 <= sent <= x.remaining, "invalid transfer")
            x.latency -= delay
            x.remaining -= sent
            self.ledger.append(ResourceLedger(*stamps, "transfer", ">".join(x.ends), *x.key,
                               transferred_bytes=float(sent), latency_used_s=float(delay), detail=x.kind))
        self.now = end

    def _settle(self):
        for x in list(self.transfers):
            if not x.remaining and not x.latency:
                self.transfers.remove(x)
                self._log("transfer_finished", x.key, purpose=x.kind, nodes=x.ends)
                if x.kind == "delivery":
                    self.records[x.key].delivered = True
        failed = set()
        for rid in sorted(self.nodes):
            rec = self._running(rid)
            if not rec or rec.remaining_cycles:
                continue
            key = self.queues[rid].pop(0)
            rec.finish_s = float(self.now)
            rec.result_version = 1
            rec.valid = key not in self._faults
            rec.state = "completed" if rec.valid else "failed"
            self._log("result", key, valid=rec.valid, version=rec.result_version, node_id=rid)
            if not rec.valid:
                failed.add(key[0])
                self._log("exception", key, reason="invalid_result")
            elif key[1] in self._requests[key[0]].output_ids:
                size = self._tasks[key].output_bytes
                if size:
                    self._transfer(key, "delivery", (rid,), size)
                else:
                    rec.delivered = True
        for rid in sorted(failed):
            self._close(rid, "failed")
        for rid, state in sorted(self.status.items()):
            if state == "accepted" and all(self.records[rid, k].valid and self.records[rid, k].delivered
                                           for k in self._requests[rid].output_ids):
                self._close(rid, "delivered")
        self._ready()

    def run(self, policy=admit, scheduler=dispatch):
        check(not self._used, "use a fresh simulator for each replay")
        self._used = True
        return self._execute(calendar(self._instance, self.horizon, self.release_delay), policy, scheduler)

    def _execute(self, batches, policy, scheduler):
        for time, batch in batches:
            while self.now < time:
                self._advance(self._next(time))
                self._settle()
                if self.now < time:
                    self._dispatch(scheduler)
            for e in batch:
                if e.kind == "deadline":
                    self._log("deadline", (e.key, ""))
                    if self.status[e.key] == "accepted":
                        self._close(e.key, "timeout")
            for e in batch:
                if e.kind == "capacity":
                    sample = self._instance.trace[int(e.key)]
                    self.nodes = {n.node_id: n for n in sample.nodes}
                    self.history.append(sample)
                    self._log("resource_report", sample=int(e.key))
            for e in batch:
                if e.kind == "release" and self.status[e.key] == "accepted":
                    for key, rec in self.records.items():
                        if key[0] == e.key and rec.state == "held":
                            rec.state = "pending"
                    self._log("released", (e.key, ""))
                    self._ready()
            for rid in sorted(e.key for e in batch if e.kind == "arrival"):
                self._arrive(rid, policy)
            self._dispatch(scheduler)
        check(len(self.closed) == len(self._requests), "incomplete episode")
        return self
