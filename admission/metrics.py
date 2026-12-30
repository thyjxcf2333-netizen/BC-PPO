"""Statistics over original requests and a shared, policy-independent window."""
from collections import Counter
from math import fsum
from .entities import check


def ratio(a, b):
    return a/b if b else None


def summarize(instance, sim):
    n = len(instance.requests)
    counts = Counter(sim.status.values())
    admitted = sum(d.accepted for d in sim.decisions)
    delivered = counts["delivered"]
    check(n == len(sim.closed) == len(sim.decisions) and
          admitted == delivered+counts["timeout"]+counts["failed"], "unresolved denominator")
    delay = [sim.closed[r.request_id]-r.arrival_s for r in instance.requests
             if sim.status[r.request_id] == "delivered"]
    compute = [row for row in sim.ledger if row.kind == "compute"]
    capacity = fsum(row.capacity_cycles_per_s*(row.end_s-row.start_s) for row in compute)
    allocated = fsum(row.cycles for row in compute)
    useful = fsum(row.cycles for row in compute if sim.status.get(row.request_id) == "delivered")
    return dict(original=n, accepted=admitted, delivered=delivered, rejected=counts["rejected"],
                timeout=counts["timeout"], failed=counts["failed"],
                on_time_rate=ratio(delivered, n), admission_rate=ratio(admitted, n),
                admitted_on_time_rate=ratio(delivered, admitted),
                non_delivery_rate=ratio(n-delivered, n),
                admitted_failure_rate=ratio(admitted-delivered, admitted),
                success_delay_s=ratio(fsum(delay), delivered),
                horizon_s=float(sim.horizon), safe_cycles=capacity, used_cycles=allocated,
                useful_cycles=useful, wasted_cycles=allocated-useful,
                total_utilization=ratio(allocated, capacity), useful_utilization=ratio(useful, capacity),
                transferred_bytes=fsum(row.transferred_bytes for row in sim.ledger))
