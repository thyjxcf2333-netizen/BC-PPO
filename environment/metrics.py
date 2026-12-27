from math import fsum


def summarize(rows, resources, completions, arrivals, reward, pre_cost, status):
    """Only closed orders contribute to flow time. Never extrapolate a partial run."""
    flow = fsum(f - arrivals[k] for k, f in completions.items())
    result = dict(status=status, completed=len(completions), total_flow=flow,
                  cumulative_reward=reward, pre_decision_cost=pre_cost)
    if status != "terminated":
        return result
    span = max(completions.values()) - min(arrivals.values())
    busy = {r.id: 0. for r in resources}
    capacity = {r.id: r.capacity for r in resources}
    by_id = {x["task"]: x for x in rows}
    waits, responses, blocking = [], [], []
    for x in rows:
        busy[x["resource"]] += x["finish"] - x["start"]
        if x["kind"] == "C":
            waits.append(x["start"] - x["ready"])
            responses.append(x["finish"] - x["ready"])
        else:
            preds = [by_id[p] for p in x["predecessors"]]
            last = max((p["finish"] for p in preds if p["kind"] == "C"), default=0)
            other = max([x["arrival"]] + [p["finish"] for p in preds if p["kind"] != "C"])
            blocking.append(max(0., last - other))

    def weighted(kind):
        ids = [r.id for r in resources if r.kind == kind]
        return fsum(busy[i] for i in ids) / (span * sum(capacity[i] for i in ids)) if ids else 0.

    result.update(mft=flow/len(completions), makespan=span, throughput=len(completions)/span,
                  compute_wait_mean=fsum(waits)/len(waits) if waits else 0.,
                  compute_response_mean=fsum(responses)/len(responses) if responses else 0.,
                  production_utilization=weighted("P"), computing_utilization=weighted("C"),
                  resource_utilization={i: busy[i]/(span*c) for i, c in capacity.items()},
                  actual_compute_blocking_total=fsum(blocking),
                  actual_compute_blocking_mean=fsum(blocking)/len(blocking) if blocking else 0.)
    return result
