import csv
from hashlib import sha256
import json
import subprocess
import sys

import pytest

from environment.entities import Order, Scenario, Task, ProductionMachine, EdgeDevice
from environment.observation import Action
from environment.scheduler_env import SchedulingEnv
from scripts.acceptance import dispatch, run


@pytest.mark.parametrize("name", ["S00", "S01"])
def test_rerun_from_manifest(tmp_path, name):
    args = [sys.executable, "-m", "scripts.acceptance", "--config", f"configs/{name}.yaml"]
    a, b = tmp_path / "first", tmp_path / "replay"
    subprocess.run(args + ["--output", a], check=True)
    subprocess.run(args + ["--output", b, "--instance", a/"instance.json"], check=True)
    manifest = json.loads((a/"manifest.json").read_text())
    assert manifest["instance_sha256"] == sha256((a/"instance.json").read_bytes()).hexdigest()
    for filename in ("schedule.json", "episode_metrics.csv", "instance.json"):
        assert (a/filename).read_bytes() == (b/filename).read_bytes()

    def decisions(folder):
        with (folder/"decision_metrics.csv").open() as f:
            return [{k: v for k, v in row.items() if k != "dispatch_ns"} for row in csv.DictReader(f)]
    assert decisions(a) == decisions(b)


def test_non_delay_and_weighted_utilization():
    s = Scenario([EdgeDevice("E1", 2), EdgeDevice("E2", 1)], [
        Order("a", 0, [Task(i, "E1", 1) for i in "abc"] + [Task("d", "E2", 2)])])
    env = SchedulingEnv()
    obs = env.reset(scenario=s)
    with pytest.raises(ValueError, match="capacity"):
        env.step([Action("E1", i) for i in "abc"])
    assert env.get_observation() == obs
    assert len(tuple(dispatch(obs))) == 3
    env, decisions, _ = run(s)
    assert len(decisions) == 2
    assert env.get_metrics()["computing_utilization"] == pytest.approx(5/6)


def test_fork_join_blocking():
    s = Scenario([ProductionMachine("M"), EdgeDevice("E", 1)], [
        Order("a", 3, [Task("p", "M", 2), Task("c", "E", 6), Task("z", "M", 1, ("p", "c"))])])
    env, _, _ = run(s)
    assert env.get_metrics()["actual_compute_blocking_total"] == 4
    assert env.get_metrics()["mft"] == 7
