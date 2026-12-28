from copy import deepcopy
from itertools import permutations, product
from math import fsum

import pytest

from baselines.rules import RULES
from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from environment.generator import s00
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import generate, TOPOLOGIES
from experiments.stage2 import run_rule, validate
from offline.certificate import verify
from offline.oracle import joint_actions, solve


def simultaneous():
    jobs = [Order(k, 0, [Task(k, "M" if k in "AB" else "E", 1)]) for k in "ABCDE"]
    return Scenario([ProductionMachine("M"), EdgeDevice("E", 2)], jobs)


def test_product_without_slot_permutations():
    env = SchedulingEnv()
    env.reset(scenario=simultaneous())
    actions = list(joint_actions(env))
    assert len(actions) == 2*3
    assert {tuple(a.task for a in action) for action in actions} == {
        (m, x, y) for m, (x, y) in product("AB", ["CD", "CE", "DE"])}
    for action in actions:
        deepcopy(env).step(action)
    proof = solve(simultaneous())
    assert proof["leaves"] == 6 and proof["nodes"] == 13
    assert verify(simultaneous(), proof).get_metrics()["mft"] == 7/5


def test_independent_permutation_reference():
    durations = (4, 1, 3, 2)
    case = Scenario([ProductionMachine("M")], [
        Order(str(i), 0, [Task(str(i), "M", d)]) for i, d in enumerate(durations)])
    proof = solve(case)
    expected = sorted(fsum((4-i)*d for i, d in enumerate(p))/4 for p in permutations(durations))
    assert proof["leaves"] == 24 and proof["nodes"] == 65
    assert sorted(n["mft"] for n in proof["tree"] if "mft" in n) == expected
    assert verify(case, proof).get_metrics()["mft"] == min(expected) == (1 + 3 + 6 + 10) / 4


@pytest.mark.parametrize("case", [s00()] + [generate(0, "diagnostic", top, orders=4, condition=202)[1]
                                        for top in TOPOLOGIES], ids=("S00", "T01", "T02", "T03"))
def test_exact_dominates_rules_and_verified(case):
    proof = solve(case)
    assert proof["stop"] == "exhausted" and proof["exact"]
    metrics, _ = validate(verify(case, proof), case)
    for mode in RULES:
        assert metrics["mft"] <= run_rule(case, mode).get_metrics()["mft"]


def test_dynamic_non_delay_domain():
    # Waiting for the short order would be better, but is illegal in this domain.
    case = Scenario([ProductionMachine("M")], [Order("A", 0, [Task("a", "M", 10)]),
                                              Order("B", 1, [Task("b", "M", 1)])])
    proof = solve(case)
    assert proof["leaves"] == 1 and proof["optimal_mft"] == 10
    assert verify(case, proof).export_schedule()[0]["start"] == 0


def test_limits_never_certify_incumbent(monkeypatch):
    case = simultaneous()
    proof = solve(case, max_nodes=3)
    assert proof["leaves"] == 1 and proof["incumbent_mft"] == 1.4
    assert proof["stop"] == "node_limit" and proof["optimal_mft"] is None and not proof["exact"]
    with pytest.raises(ValueError):
        verify(case, proof)
    assert solve(case, max_nodes=13)["exact"]
    assert solve(case, max_tasks=4)["stop"] == "task_limit"
    times = iter([0., 2.])
    monkeypatch.setattr("offline.oracle.monotonic", lambda: next(times))
    stopped = solve(case, seconds=1.)
    assert not stopped["exact"] and stopped["stop"] == "time_limit" and stopped["optimal_mft"] is None


@pytest.mark.parametrize("bad", ("duplicate", "omission", "leaf", "minimum"))
def test_reject_corrupt_proof(bad):
    case = simultaneous()
    proof = solve(case)
    tree = proof["tree"]
    if bad == "duplicate":
        tree[3]["action"] = tree[1]["action"][::-1]
    elif bad == "omission":
        del tree[-2:]
        proof.update(nodes=len(tree), leaves=5)
    elif bad == "leaf":
        tree[2]["mft"] = 0
    else:
        proof["optimal_mft"] = 0
    with pytest.raises(ValueError):
        verify(case, proof)
