from collections import Counter
import inspect
import math

import pytest

from baselines.rules import critical_paths, dispatch, RULES
from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from environment.generator import s00
from environment.observation import Action, Observation, State, remaining
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import config, digest, generate, rate, GRAPHS, TOPOLOGIES
from experiments.stage2 import run_rule, validate, summarize


def competition():
    # D has the longest path, C the most unfinished work, B the shortest first task.
    orders = [Order(k, 0, [Task(k, "M", d)] +
                    [Task(k+str(i), "E", w, (k,)) for i, w in enumerate(tail)])
              for k, d, tail in [("A", 3, []), ("B", 1, []),
                                 ("C", 2, [4, 4]), ("D", 2, [7])]]
    return Scenario([ProductionMachine("M"), EdgeDevice("E", 2)], orders)


@pytest.mark.parametrize("rule,task", zip(RULES, "ABCD"))
def test_priority_and_no_mutation(rule, task):
    env = SchedulingEnv()
    obs = env.reset(scenario=competition())
    assert dispatch(obs, rule) == (Action("M", task),)
    assert env.get_observation() == obs


@pytest.mark.parametrize("rule", RULES)
def test_ties_ready_then_id(rule):
    case = Scenario([ProductionMachine("M")],
                    [Order(k, a, [Task(k, "M", d)]) for k, a, d in
                     [("X", 0, 5), ("A", 2, 1), ("C", 1, 1), ("B", 1, 1)]])
    env = run_rule(case, rule)
    assert [r["task"] for r in env.export_schedule()] == list("XBCA")


def test_diamond_longest_path_counts_join_once():
    order = Order("O", 0, [Task("end", "M", 3, ("left", "right")),
                           Task("left", "E", 2, ("root",)), Task("right", "E", 6, ("root",)),
                           Task("root", "M", 1)])
    case = Scenario([ProductionMachine("M"), EdgeDevice("E", 2)], [order])
    obs = SchedulingEnv().reset(scenario=case)
    assert critical_paths(obs) == dict(root=10, left=5, right=9, end=3)


def partial_case(sample, future):
    return Scenario([ProductionMachine("M"), EdgeDevice("E", 2)], [
        Order("O", 0, [Task("busy", "E", 5, (), .2, sample), Task("Z", "M", 1)]),
        Order("A", 0, [Task("A", "M", 2)]),
        Order("B", 1, [Task("B", "M", 2.5)]),
        Order("F", future, [Task("F", "M", 100)])])


def test_observation_only_and_running_work():
    snapshots = []
    for case in [partial_case(4., 8.), partial_case(30., 100.)]:
        env = SchedulingEnv()
        env.reset(scenario=case)
        snapshots.append(env.step([Action("M", "A"), Action("E", "busy")])[0])
    a, b = snapshots
    assert a == b and isinstance(a, Observation)
    assert set(inspect.signature(dispatch).parameters) == {"obs", "rule"}
    assert all(t.id != "F" and not hasattr(t, "sample") for t in a.tasks)
    running, = [t for t in a.tasks if t.state == State.RUNNING]
    assert running.remaining == remaining(5, .2, 2)
    assert dispatch(a, "MWKR") == (Action("M", "Z"),)
    for rule in RULES:
        assert dispatch(a, rule) == dispatch(b, rule)


@pytest.mark.parametrize("rule", RULES)
def test_two_free_slots_then_one(rule):
    case = Scenario([EdgeDevice("E", 2)], [Order(k, 0, [Task(k, "E", v)])
                                            for k, v in zip("ABCD", (1, 2, 3, 4))])
    env = SchedulingEnv()
    obs = env.reset(scenario=case)
    counts = []
    while True:
        action = dispatch(obs, rule)
        counts.append(len(action))
        assert len(set(action)) == len(action) == min(obs.resources[0].free, obs.resources[0].ready_count)
        assert all(a in env.get_feasible_actions()["E"] for a in action)
        obs, _, done, cut, _ = env.step(action)
        assert not cut
        if done:
            break
    assert counts == [2, 1, 1]
    validate(env, case)


def test_s00_hand_calculation():
    env = run_rule(s00(), "FIFO")
    m, trace = validate(env, s00())
    assert m["mft"] == 17 and m["cumulative_reward"] == -51
    assert [(t["task"], t["start"], t["finish"]) for t in trace] == [
        ("AP1", 0, 2), ("BP1", 2, 5), ("AC1", 2, 8), ("CP1", 5, 7),
        ("AP2", 8, 10), ("BC1", 8, 10), ("BP2", 10, 18), ("CC1", 10, 13), ("CP2", 18, 23)]


@pytest.mark.parametrize("top", TOPOLOGIES)
def test_templates_arrivals_and_paired_realizations(top):
    cfg = config()["scenario"]
    case = generate(20, "diagnostic", top, **cfg)[1]
    assert case == generate(20, "diagnostic", top, **cfg)[1]
    assert digest(case) != digest(generate(21, "diagnostic", top, **cfg)[1])
    assert len(case.orders) == 30 and case.orders[0].arrival == 0
    assert all(x.arrival < y.arrival for x, y in zip(case.orders, case.orders[1:]))
    assert [r.capacity for r in case.resources] == [1, 1, 1, 1, 2, 2]
    assert rate(top, **cfg) == pytest.approx(.8/8.75)
    assert rate(top, capacity=1) == pytest.approx(.8/17.5)
    assert rate(top, machines=1) == pytest.approx(.8/24)
    assert rate(top, multiplier=1) == pytest.approx(.8/6)
    for o in case.orders:
        assert len(o.tasks) == 7
        assert Counter(t.resource for t in o.tasks) == dict(M1=1, M2=1, M3=1, M4=1, E1=2, E2=1)
        for t in o.tasks:
            assert t.predecessors == tuple(o.id+p for p in GRAPHS[top][t.id[len(o.id):]])
            if t.resource.startswith("E"):
                assert t.cv == .2 and t.mean in (2.5, 5., 7.5, 10., 12.5, 15.)
    original = digest(case)
    for rule in RULES:
        metrics, trace = validate(run_rule(case, rule), case)
        assert len(trace) == 210 and original == digest(case)
        assert math.isclose(metrics["cumulative_reward"] - metrics["pre_decision_cost"],
                            -30*metrics["mft"], rel_tol=1e-12)


def test_graph_edges():
    assert GRAPHS["join"] == dict(P1=(), C1=("P1",), C2=("P1",), P2=("C1", "C2"),
                                   C3=("P2",), P3=("C3",), P4=("P3",))
    assert GRAPHS["branch"] == dict(P1=(), C1=("P1",), C2=("P1",), P2=("C1",),
                                     P3=("C2",), C3=("P2", "P3"), P4=("C3",))
    nodes = "P1 C1 P2 C2 P3 C3 P4".split()
    assert GRAPHS["serial"] == {v: (nodes[i-1],) if i else () for i, v in enumerate(nodes)}


def test_no_missing_or_mismatched_pairs():
    cfg = dict(config(), instances_per_template=1)
    rows = [dict(case=t+"-020", group="paired", rule=r, sha256=t, status="terminated", mft=3)
            for t in cfg["templates"] for r in RULES]
    assert len(list(summarize(rows, cfg))) == 16
    for bad in [rows[:-1], rows+[rows[-1]], rows[:-1]+[dict(rows[-1], sha256="bad")]]:
        with pytest.raises(ValueError):
            list(summarize(bad, cfg))
