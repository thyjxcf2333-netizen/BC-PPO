"""Deterministic reference dispatch. Never decides request admission."""
from math import inf, isfinite
from .entities import exact, check
from .observation import Assignment

VERSION = "eft-fifo-reservations-1"


def link(nodes, endpoints):
    peers = [nodes[k] for k in endpoints]
    rate = min(exact(n.link_bytes_per_s) for n in peers) if all(n.reachable for n in peers) else 0
    return rate, max(exact(n.latency_s) for n in peers)


def inputs(task, node_id, tasks):
    if task.task.input_bytes:
        yield "input", (node_id,), task.task.input_bytes
    for parent, size in zip(task.task.predecessors, task.task.edge_bytes):
        source = tasks[task.request_id, parent]
        check(source.valid and source.state == "completed", "invalid predecessor")
        if source.node_id != node_id and size:
            yield "dependency:"+parent, (source.node_id, node_id), size


def duration(nodes, endpoints, size):
    if not size:
        return 0.
    rate, latency = link(nodes, endpoints)
    return float(latency + size/rate) if rate else inf


def dispatch(snapshot):
    tasks = {t.key: t for t in snapshot.tasks}
    nodes = {n.node_id: n for n in snapshot.nodes}
    free = {}
    for rid, queue in snapshot.queues:
        rate = float(nodes[rid].rate)
        delay = 0.
        for key in queue:
            t = tasks[key]
            delay = max(delay, t.inputs_ready_in_s) + t.remaining_cycles/rate if rate else inf
        free[rid] = delay
    actions = []
    ready = sorted((t for t in tasks.values() if t.state == "ready"),
                   key=lambda t: (t.deadline_s, t.arrival_s, t.key))
    for t in ready:
        options = []
        for rid in t.task.compatible_node_ids:
            rate = float(nodes[rid].rate)
            if not rate:
                continue
            data = max((duration(nodes, ends, size) for _, ends, size in inputs(t, rid, tasks)),
                       default=0.)
            finish = max(free[rid], data) + t.remaining_cycles/rate
            delivery = duration(nodes, (rid,), t.task.output_bytes) if t.output else 0.
            if isfinite(finish + delivery):
                options.append((finish + delivery, rid, finish))
        if options:
            _, winner, free_at = min(options)
            free[winner] = free_at
            actions.append(Assignment(*t.key, winner))
    return tuple(actions)
