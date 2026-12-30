"""Necessary conditions on a specified path. Never prune, reject or infer individual
failed IDs from aggregate overload. Only the offline auditor uses realized paths.
"""
from dataclasses import dataclass
from fractions import Fraction
from graphlib import TopologicalSorter
from math import inf, nextafter

from .entities import check, exact


@dataclass(frozen=True)
class Bounds:
    capacity: tuple  # (deadline, node set, required cycles, available cycles)
    critical: tuple  # (request id, optimistic delay, time budget)

    @property
    def flagged(self):
        return bool(self.capacity or self.critical)


def inspect_path(requests, path, snapshot=None):
    """All requests already visible. Optional snapshot credits completed work and
    ignores in-flight bytes conservatively. New, unassigned jobs pay mandatory bytes.
    """
    start = exact(path[0].time_s)
    check(all(a.time_s < b.time_s for a,b in zip(path,path[1:])), "unordered supply")
    check(all(exact(r.arrival_s) <= start < exact(r.deadline_s) for r in requests), "unseen or expired")
    check(len({r.request_id for r in requests}) == len(requests), "duplicate request")
    if snapshot is not None:
        check(exact(snapshot.time_s) == start, "inconsistent cutoff")
    views = {v.key: v for v in snapshot.tasks} if snapshot else {}
    servers = frozenset(n.node_id for n in path[0].nodes if n.role != "manager")
    groups = {servers}
    work, critical = [], []
    for request in requests:
        rid = request.request_id
        deadline = exact(request.deadline_s)
        observations = [n for s in path if exact(s.time_s) < deadline for n in s.nodes
                        if n.node_id in servers and n.reachable]
        peak = {k: max((n.rate for n in observations if n.node_id == k), default=0) for k in servers}
        links = {k: max((exact(n.link_bytes_per_s) for n in observations if n.node_id == k),
                        default=0) for k in servers}

        def network(size, *ends):
            # Zero propagation is optimistic. Parallel transfers overlap.
            if not size:
                return 0
            rate = min(links[k] for k in ends)
            return size/rate if rate else inf

        tasks = {t.task_id:t for t in request.tasks}
        finish = {}
        for k in TopologicalSorter({k:t.predecessors for k,t in tasks.items()}).static_order():
            t = tasks[k]
            view = views.get((rid,k))
            options = frozenset(t.compatible_node_ids) & servers
            if view and view.node_id is not None:
                options &= {view.node_id}
            if view and view.state == "completed":
                finish[k] = {j: 0 for j in options}
                continue
            cycles = exact(t.work_cycles)
            if view:
                # Round down the observable float, never overstate residual work.
                cycles = max(0, Fraction(nextafter(view.remaining_cycles, -inf)))
            groups.add(options)
            work.append((deadline, options, cycles))
            assigned = view and view.node_id is not None
            finish[k] = {}
            for j in options:
                if not peak[j]:
                    continue
                ready = 0 if assigned else network(t.input_bytes, j)
                for p, size in zip(t.predecessors,t.edge_bytes):
                    best = min((end + (0 if assigned or i == j else network(size,i,j))
                                for i,end in finish[p].items()), default=inf)
                    ready = max(ready, best)
                output = network(t.output_bytes, j) if k in request.output_ids else 0
                finish[k][j] = ready + cycles/peak[j] + output
        delay = max(min(finish[k].values(), default=inf) for k in request.output_ids)
        if delay > deadline-start:
            critical.append((rid, float(delay), float(deadline-start)))

    capacity = []
    for deadline in sorted({d for d, _, _ in work}):
        available = {j: Fraction(0) for j in servers}
        for i, s in enumerate(path):
            end = min(deadline, exact(path[i+1].time_s)) if i+1 < len(path) else deadline
            dt = max(0, end-exact(s.time_s))
            for n in s.nodes:
                if n.node_id in servers:
                    available[n.node_id] += n.rate * dt
        for group in sorted(groups, key=lambda g: sorted(g)):
            need = sum(v for d, options, v in work if d <= deadline and options <= group)
            supply = sum(available[j] for j in group)
            if need > supply:
                capacity.append((float(deadline), tuple(sorted(group)), float(need), float(supply)))
    return Bounds(tuple(capacity), tuple(critical))
