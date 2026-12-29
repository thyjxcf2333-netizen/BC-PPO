"""Competition is measured once per decision, before any slot is filled."""
from collections import Counter
from math import fsum, isclose

from baselines.rules import Rule
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import digest
from .generate import RESOURCES, IDS

MODES = ("FIFO", "GreedyQO")
DOMAINS = ("P", "C")
FLAGS = ("any", "P", "C", "both")
EVENT_FIELDS = ["scene", "index", "mode", "event", "time", "actions"] + [
    f"{r}_{k}" for r in RESOURCES for k in ("ready", "free")]


def inspect_event(resources):
    """Return snapshot counters and one record per competing resource."""
    counts = Counter()
    hits = []
    for r in resources:
        domain = r.kind
        counts[domain+"_queue"] += r.ready_count
        if 0 < r.free < r.ready_count:
            counts[domain] = 1
            counts[domain+"_contests"] += 1
            counts[domain+"_candidates"] += r.ready_count
            counts[domain+"_slots"] += r.free
            hits.append((domain, r.id, r.ready_count, r.free))
    counts["any"] = max(counts["P"], counts["C"])
    counts["both"] = min(counts["P"], counts["C"])
    return counts, hits


def simulate(case, name, idx, mode, events, contests, errors):
    env = SchedulingEnv()
    obs = env.reset(scenario=case)
    rule = Rule(mode, errors=errors)
    totals, peaks = Counter(), Counter()
    event = 0
    while True:
        if tuple(r.id for r in obs.resources) != RESOURCES:
            raise ValueError("unexpected resource order")
        event += 1
        counts, hits = inspect_event(obs.resources)
        totals.update(counts)
        for d in DOMAINS:
            peaks[d] = max(peaks[d], counts[d+"_queue"])
        actions, _ = rule.act(obs, greedy=True)
        prefix = [name, idx, mode, event, obs.time]
        events.writerow(prefix + [" ".join(a.task for a in actions)] +
                        [v for r in obs.resources for v in (r.ready_count, r.free)])
        for hit in hits:
            contests.writerow(prefix + list(hit))
        obs, _, done, cut, _ = env.step(actions)
        if cut:
            raise ValueError("truncated episode")
        if done:
            break
    metrics = env.get_metrics()
    trace = env.export_schedule()
    if (metrics["completed"] != len(case.orders) or len(trace) != 7*len(case.orders)
            or not isclose(metrics["total_flow"], metrics["pre_decision_cost"] -
                           metrics["cumulative_reward"], rel_tol=1e-11)):
        raise ValueError("completion or reward identity")
    row = dict(scene=name, index=idx, mode=mode, sha256=digest(case), events=event,
               mft=metrics["mft"], span=metrics["makespan"])
    for k in FLAGS:
        row[k+"_events"] = totals[k]
        row[k+"_share"] = totals[k]/event
    for d in DOMAINS:
        for metric in ("contests", "candidates", "slots", "queue"):
            key = d + "_" + metric
            row[key] = totals[key]
        row[d+"_queue_peak"] = peaks[d]
        row[d+"_queue_mean"] = totals[d+"_queue"]/event
        # Waiting area includes processing-free intervals with no dispatch decision.
        area = fsum(t["start"]-t["ready"] for t in trace if t["kind"] == d)
        row[d+"_queue_time_mean"] = area/row["span"]
    for r in RESOURCES:
        row[r+"_util"] = metrics["resource_utilization"][r]
    return row


def summarize(rows, n):
    groups = {(s, m): [] for s in IDS for m in MODES}
    hashes = {}
    for row in rows:
        scene, i, mode = row["scene"], row["index"], row["mode"]
        if hashes.setdefault((scene, i), row["sha256"]) != row["sha256"]:
            raise ValueError("different inputs within pair")
        groups[scene, mode].append(row)
    if len(set(hashes.values())) != len(IDS)*n:
        raise ValueError("missing or repeated inputs")
    for (scene, mode), group in groups.items():
        if sorted(r["index"] for r in group) != list(range(n)):
            raise ValueError("incomplete or duplicate episodes")

        def total(key):
            return fsum(r[key] for r in group)

        events = int(total("events"))
        result = dict(scene=scene, mode=mode, instances=n, events=events, mft=total("mft")/n)
        for k in FLAGS:
            count = int(total(k+"_events"))
            result[k+"_events"] = count
            result[k+"_share"] = count/events
            result[k+"_instance_mean"] = total(k+"_share")/n
        for d in DOMAINS:
            hits = int(total(d+"_contests"))
            result[d+"_contests"] = hits
            for suffix in ("candidates", "slots"):
                result[d+"_"+suffix+"_mean"] = total(d+"_"+suffix)/hits if hits else None
            result[d+"_queue_mean"] = total(d+"_queue")/events
            result[d+"_queue_time_mean"] = total(d+"_queue_time_mean")/n
            result[d+"_queue_peak"] = max(r[d+"_queue_peak"] for r in group)
        for r in RESOURCES:
            result[r+"_util"] = total(r+"_util")/n
        yield result
