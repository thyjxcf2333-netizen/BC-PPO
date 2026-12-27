"""Stage-one acceptance harness. Dispatch solely from the observable snapshot."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import numpy
import yaml

from environment.entities import Scenario
from environment.generator import generate
from environment.observation import Action, State
from environment.scheduler_env import SchedulingEnv


def dispatch(obs, reverse=False):
    for r in obs.resources:
        ready = [t for t in obs.tasks if t.resource == r.id and t.state == State.READY]
        ordered = sorted(ready, key=lambda t: (t.ready, t.id), reverse=reverse)
        for t in ordered[:r.free]:
            yield Action(r.id, t.id)


def run(instance, reverse=False):
    env = SchedulingEnv()
    start = perf_counter_ns()
    obs = env.reset(scenario=instance)
    decisions = []
    while True:
        begin = perf_counter_ns()
        actions = tuple(dispatch(obs, reverse))
        elapsed = perf_counter_ns() - begin
        new_obs, reward, done, truncated, _ = env.step(actions)
        decisions.append(dict(event=len(decisions), time=obs.time,
                              candidates=sum(r.ready_count for r in obs.resources if r.free),
                              tasks=" ".join(a.task for a in actions),
                              dispatch_ns=elapsed, reward=reward))
        obs = new_obs
        if done or truncated:
            break
    return env, decisions, perf_counter_ns() - start


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/S00.yaml"))
    parser.add_argument("--seed", type=int, default=42, choices=[42])
    parser.add_argument("--instance", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("stage", 1) != 1 or config.get("purpose", 1) != 1:
        parser.error("development acceptance only")
    instance = generate(args.seed, **config)
    if args.instance:
        replay = Scenario.from_json(args.instance.read_text(encoding="utf-8"))
        if replay != instance:
            parser.error("instance differs from seed/config")
        instance = replay
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    env, decisions, wall = run(instance)
    digest = sha256(instance.to_json().encode()).hexdigest()
    metrics = env.get_metrics()
    metrics["resource_utilization"] = json.dumps(metrics["resource_utilization"], sort_keys=True)
    revision = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True, check=False)
    manifest = dict(synthetic=True, driver="stage1 FIFO acceptance", config=config,
                    config_sha256=sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    seed=args.seed, namespace=[args.seed, 1, 1, config["condition"], config["instance"]],
                    streams={"arrival": 1, "design": 2, "compute": 3} if config["name"] != "S00" else {},
                    instance_sha256=digest, code_commit=revision.stdout.strip() or None,
                    python=platform.python_version(), numpy=numpy.__version__, yaml=yaml.__version__,
                    system=platform.system(), machine=platform.machine(), cpu=platform.processor(),
                    simulation_ns=wall, events=len(decisions))
    for filename, data in [("instance", instance.to_json()), ("manifest", json.dumps(manifest, indent=2))]:
        (out / f"{filename}.json").write_bytes(data.encode())
    env.export_schedule(out / "schedule.json")
    write_csv(out / "decision_metrics.csv", decisions)
    write_csv(out / "episode_metrics.csv", [dict(condition=config["condition"],
                                                instance=config["instance"], **metrics)])
    print(config["name"], digest, len(decisions), "decisions", metrics)


if __name__ == "__main__":
    main()
