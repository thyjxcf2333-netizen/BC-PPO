import json
import math
from dataclasses import FrozenInstanceError
from copy import deepcopy

import pytest

from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from environment.events import EPS, EventQueue
from environment.generator import generate, s00
from environment.observation import Action, State, remaining
from environment.scheduler_env import SchedulingEnv, DeadlockError
from scripts.acceptance import dispatch, run


def test_manual_all_nine(tmp_path):
    env, steps, _ = run(s00())
    expected = {"AP1": (0, 2), "AC1": (2, 8), "AP2": (8, 10),
                "BP1": (2, 5), "BC1": (8, 10), "BP2": (10, 18),
                "CP1": (5, 7), "CC1": (10, 13), "CP2": (18, 23)}
    path = tmp_path / "schedule.json"
    trace = env.export_schedule(path)
    assert json.loads(path.read_text()) == trace
    assert {r["task"]: (r["start"], r["finish"]) for r in trace} == expected
    assert sum(s["reward"] for s in steps) == -51
    assert [s["time"] for s in steps] == [0, 2, 5, 8, 10, 18]
    m = env.get_metrics()
    assert (m["mft"], m["makespan"], m["throughput"]) == (17, 23, 3/23)
    assert m["compute_wait_mean"] == 2
    assert m["compute_response_mean"] == 17/3
    assert m["production_utilization"] == 22/46
    assert m["computing_utilization"] == 11/23
    assert m["actual_compute_blocking_total"] == 31


@pytest.mark.parametrize("options", [
    dict(orders=1), {}, dict(orders=100, cv=.5, capacity=1, rho=1.1),
    dict(orders=50, topology="branch", capacity=4, arrival="piecewise"),
    dict(orders=8, arrival="fixed", interval=0, cv=0), dict(orders=10, cv=3),
])
def test_invariants(options):
    instance = generate(**options)
    env, decisions, _ = run(instance)
    rows = env.export_schedule()
    by_id = {r["task"]: r for r in rows}
    assert len(rows) == len(by_id) == sum(len(o.tasks) for o in instance.orders)
    flow = 0
    for o in instance.orders:
        flow += max(by_id[t.id]["finish"] for t in o.tasks) - o.arrival
        for t in o.tasks:
            r = by_id[t.id]
            assert r["resource"] == t.resource
            assert r["ready"] == max([o.arrival]+[by_id[p]["finish"] for p in t.predecessors])
            assert r["start"] >= r["ready"]
            assert r["finish"] - r["start"] == pytest.approx(t.duration)
    for res in instance.resources:
        occupied = 0
        events = [(r[key], change) for r in rows if r["resource"] == res.id
                  for key, change in (("start", 1), ("finish", -1))]
        for _, change in sorted(events):
            occupied += change
            assert 0 <= occupied <= res.capacity
        assert occupied == 0
    assert env.get_metrics()["mft"] == pytest.approx(flow/len(instance.orders))
    assert sum(d["reward"] for d in decisions) == pytest.approx(-flow)
    assert env.get_metrics()["pre_decision_cost"] == 0
    assert env.get_observation().tasks == ()
    assert env.get_feasible_actions() == {}


def test_exogenous_pairing():
    scenario = generate(orders=12, arrival="fixed", interval=0)
    def samples(reverse):
        env, _, _ = run(scenario, reverse)
        return {x["task"]: x["finish"] - x["start"] for x in env.export_schedule()}
    a, b = samples(False), samples(True)
    assert list(a) != list(b)
    assert a == pytest.approx(b)


def test_simultaneous_join_and_arrival():
    scenario = Scenario([ProductionMachine("M"), EdgeDevice("E", 2)], [
        Order("a", 0, [Task("p", "M", 2), Task("c", "E", 2), Task("d", "E", 2),
                       Task("j", "M", 1, ("p", "c", "d"))]),
        Order("b", 2, [Task("b", "M", 2)])])
    env = SchedulingEnv()
    obs = env.reset(scenario=scenario)
    obs, reward, *_ = env.step(dispatch(obs))
    assert reward == -2 and obs.time == 2
    assert env.get_feasible_actions() == {"M": (Action("M", "b"), Action("M", "j"))}
    env.step([Action("M", "j")])
    env.step([Action("M", "b")])
    assert env.get_metrics()["actual_compute_blocking_total"] == 0


@pytest.mark.parametrize("gap,ready", [(EPS/2, 2), (2*EPS, 1)])
def test_tolerance(gap, ready):
    s = Scenario([ProductionMachine("M")], [Order(str(i), i*gap, [Task(str(i), "M", 1)])
                                            for i in range(2)])
    env = SchedulingEnv()
    obs = env.reset(scenario=s)
    assert len(obs.tasks) == ready
    env, steps, _ = run(s)
    m = env.get_metrics()
    assert m["pre_decision_cost"] == (gap if ready == 2 else 0)
    net = sum(x["reward"] for x in steps) - m["pre_decision_cost"]
    assert net == pytest.approx(-m["total_flow"], abs=1e-14)
    assert all(r["start"] >= r["arrival"] for r in env.export_schedule())


def test_atomic_rejection_and_deadlock():
    env = SchedulingEnv()
    obs = env.reset(scenario=s00())
    env.step(dispatch(obs))
    good = tuple(dispatch(env.get_observation()))
    before = deepcopy(env)
    for invalid in [(), good[:1], good[:1]*2, (good[0], Action("M1", "CP1")),
                    (good[0], Action("E1", "BC1")), (good[0], Action("E1", "unknown"))]:
        with pytest.raises(ValueError):
            env.step(invalid)
        assert env.get_observation() == before.get_observation()
        assert env.export_schedule() == before.export_schedule()
        assert env.get_metrics() == before.get_metrics()
    assert env.step(good) == before.step(reversed(good))
    env._events = EventQueue()  # fault injection, valid DAGs cannot deadlock normally
    with pytest.raises(DeadlockError):
        env._advance()
    assert env.get_metrics()["status"] == "deadlock"


def test_truncation():
    env = SchedulingEnv(max_decisions=1)
    obs = env.reset(scenario=s00())
    obs, reward, terminated, truncated, _ = env.step(dispatch(obs))
    assert reward == -6 and truncated and not terminated and obs.tasks
    assert "mft" not in env.get_metrics()
    with pytest.raises(RuntimeError):
        env.step(dispatch(obs))


def test_hidden_future_and_residual():
    def snapshot(sample, future):
        a = Order("a", 0, [Task("x", "E", 2, (), .5, sample)])
        b = Order("b", 1, [Task("y", "M", 1)])
        env = SchedulingEnv()
        obs = env.reset(scenario=Scenario([EdgeDevice("E", 1), ProductionMachine("M")], [a, b]+future))
        obs, *_ = env.step(dispatch(obs))
        assert env.export_schedule()[0]["finish"] is None
        assert obs.tasks[0].state == State.RUNNING and obs.tasks[0].finish is None
        assert obs.tasks[0].remaining == pytest.approx(remaining(2, .5, 1))
        with pytest.raises(FrozenInstanceError):
            obs.tasks[0].mean = 22
        return obs, tuple(dispatch(obs)), env.get_feasible_actions()
    assert snapshot(3, []) == snapshot(100, [Order("c", 5, [Task("z", "M", 5)])])


def test_remaining_long_tail():
    assert remaining(1, 0, 2) == 0
    assert remaining(5, 0, 1) == 4
    assert remaining(5, .2, 0) == 5
    assert remaining(2, .5, 2) == pytest.approx(2*math.erfc(-math.sqrt(math.log1p(.25)/8))
                                             / math.erfc(math.sqrt(math.log1p(.25)/8))-2)
    assert 0 < remaining(2, .2, 1e6) < 1e6


def test_skip_no_action_and_idle():
    s = Scenario([ProductionMachine("M")], [
        Order("a", 1, [Task("a", "M", 5)]), Order("b", 2, [Task("b", "M", 1)]),
        Order("c", 10, [Task("c", "M", 1)])])
    env, decisions, _ = run(s)
    assert [d["time"] for d in decisions] == [1, 6, 10]
    assert [d["reward"] for d in decisions] == [-9, -1, -1]
    assert env.get_metrics()["makespan"] == 10
