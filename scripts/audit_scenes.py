"""Replay the frozen dispatches without calling either policy or a learner."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import lzma
from math import fsum, isclose
from pathlib import Path

from environment.entities import Scenario
from environment.events import EPS
from environment.observation import State
from environment.scheduler_env import SchedulingEnv
from scene_diagnostics.generate import config, generate, IDS
from scene_diagnostics.measure import summarize


def check(ok, name):
    if not ok:
        raise ValueError(name)


def read_table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def replay(case, episode, raw, hits, signals):
    name, mode = episode["scene"], episode["mode"]
    key = (name, episode["index"], mode)
    env = SchedulingEnv()
    obs = env.reset(scenario=case)
    count, peaks = Counter(), Counter()
    durations = {t.id: t.duration for order in case.orders for t in order.tasks}
    # Offline attribution only. Neither policy has access to these completion times.
    ends = []
    step = 0
    while True:
        step += 1
        row = next(raw)
        prefix = [*key, str(step), str(obs.time)]
        check([row[k] for k in ("scene", "index", "mode", "event", "time")] == prefix, "event")
        # Recompute all ready sets from TaskView and capacity minus occupied slots.
        waiting = Counter(t.resource for t in obs.tasks if t.state == State.READY)
        busy = Counter(t.resource for t in obs.tasks if t.state == State.RUNNING)
        released = {rid for rid, end in ends if abs(end-obs.time) <= EPS}
        ends = [(rid, end) for rid, end in ends if end > obs.time]
        signals["joint_release"] += int(len({rid[0] for rid in released}) == 2)
        active, choices = set(), set()
        queues = Counter()
        for r in obs.resources:
            q, f = waiting[r.id], r.capacity - busy[r.id]
            d = r.kind
            check((int(row[r.id+"_ready"]), int(row[r.id+"_free"])) == (q, f), "snapshot")
            queues[d] += q
            if q > 0 and f > 0:
                active.add(d)
                if q > f:
                    choices.add(d)
                    signals["contests"] += 1
                    signals["without_release"] += int(r.id not in released)
                    check(next(hits) == prefix + [d, r.id, str(q), str(f)], "contest")
                    count[d+"_contests"] += 1
                    count[d+"_candidates"] += q
                    count[d+"_slots"] += f
        signals["events"] += 1
        signals["dual_ready"] += int(all(queues.values()) and len(queues) == 2)
        signals["dual_dispatch"] += int(len(active) == 2)
        signals["dual_contest"] += int(len(choices) == 2)
        signals["P_contest_C_dispatch"] += int("P" in choices and "C" in active)
        signals["C_contest_P_dispatch"] += int("C" in choices and "P" in active)
        for d in ("P", "C"):
            count[d+"_events"] += int(d in choices)
            count[d+"_queue"] += queues[d]
            peaks[d] = max(peaks[d], queues[d])
        count["any_events"] += int(bool(choices))
        count["both_events"] += int(len(choices) == 2)
        legal = {a.task: a for group in env.get_feasible_actions().values() for a in group}
        actions = tuple(legal[k] for k in row["actions"].split())
        ends.extend((a.resource, obs.time + durations[a.task]) for a in actions)
        obs, _, done, cut, _ = env.step(actions)
        check(not cut, "truncated")
        if done:
            break
    check(int(episode["events"]) == step, "steps")
    metrics = env.get_metrics()
    trace = env.export_schedule()
    computed = dict(events=step, span=metrics["makespan"], mft=metrics["mft"])
    for k in ("any", "P", "C", "both"):
        computed[k+"_events"] = count[k+"_events"]
        computed[k+"_share"] = count[k+"_events"]/step
    for d in ("P", "C"):
        for suffix in ("_contests", "_candidates", "_slots", "_queue"):
            computed[d+suffix] = count[d+suffix]
        computed[d+"_queue_peak"] = peaks[d]
        computed[d+"_queue_mean"] = count[d+"_queue"]/step
        computed[d+"_queue_time_mean"] = fsum(
            t["start"]-t["ready"] for t in trace if t["kind"] == d)/computed["span"]
    for r in case.resources:
        work = fsum(t["finish"]-t["start"] for t in trace if t["resource"] == r.id)
        computed[r.id+"_util"] = work/(r.capacity*computed["span"])
    for k, v in computed.items():
        check(isclose(float(episode[k]), v, rel_tol=1e-12, abs_tol=1e-12), k)
    return dict(scene=name, mode=mode, index=int(episode["index"]), sha256=episode["sha256"], **computed)


def audit(root):
    meta = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    cfg = config()
    check(cfg == meta["config"], "config")
    for data, base in [(meta["files"], root), (meta["sources"], Path("."))]:
        for name, expected in data.items():
            check(sha256((base/name).read_bytes()).hexdigest() == expected, name)
    episodes = iter(read_table(root/"episodes.csv"))
    signals = {(s, m): Counter() for s in IDS for m in ("FIFO", "GreedyQO")}
    pairs = []
    with (lzma.open(root/"events.csv.xz", "rt") as events,
          lzma.open(root/"contests.csv.xz", "rt") as contests,
          lzma.open(root/"cases.jsonl.xz", "rt") as cases):
        raw = csv.DictReader(events)
        hits = csv.reader(contests)
        next(hits)
        check(len(meta["cases"]) == 180, "case count")
        for rec in meta["cases"]:
            name, i = rec["scene"], rec["index"]
            text = next(cases).rstrip("\n")
            case = Scenario.from_json(text)
            generated, templates = generate(cfg, name, i)
            check(templates == rec["templates"] and text == generated.to_json(), "regeneration")
            check(sha256(text.encode()).hexdigest() == rec["sha256"], "case digest")
            for mode in ("FIFO", "GreedyQO"):
                episode = next(episodes)
                check((episode["scene"], int(episode["index"]), episode["mode"], episode["sha256"])
                      == (name, i, mode, rec["sha256"]), "pair")
                pairs.append(replay(case, episode, raw, hits, signals[name, mode]))
        for stream in (episodes, raw, hits, cases):
            check(next(stream, None) is None, "extra records")
    for stored, computed in zip(read_table(root/"summary.csv"), summarize(pairs, 30), strict=True):
        for k, v in computed.items():
            if isinstance(v, str) or v is None:
                check(stored[k] == (v or ""), k)
            else:
                check(isclose(float(stored[k]), v, rel_tol=1e-12, abs_tol=1e-12), k)
    print("scene,mode,events,dual_ready,dual_dispatch,P_contest_C_dispatch,C_contest_P_dispatch,dual_contest,joint_release,contests,without_release")
    for (scene, mode), counts in signals.items():
        print(scene, mode, *(counts[k] for k in ("events", "dual_ready", "dual_dispatch",
              "P_contest_C_dispatch", "C_contest_P_dispatch", "dual_contest", "joint_release", "contests", "without_release")), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("results/scenes"))
    audit(parser.parse_args().data)
