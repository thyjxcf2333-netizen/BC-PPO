from copy import deepcopy
from dataclasses import replace
import math

import pytest

from coupling.predictor import Predictor, predict
from environment.entities import EdgeDevice, Order, ProductionMachine, Scenario, Task
from environment.generator import s00
from environment.observation import Action
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import generate, digest, rate, TOPOLOGIES
from scripts.acceptance import dispatch, run


def test_s00_fifo_hand_and_centering():
    obs = SchedulingEnv().reset(scenario=s00())
    before = deepcopy(obs)
    predictor = Predictor()
    scores = predictor.predict(obs, "M1")
    assert scores["AP1"].q == (12, 6, 51)
    assert len(scores) == predictor.branches == 3
    assert all(f.valid for f in scores.values())
    for col in zip(*(f.g for f in scores.values())):
        assert sum(col) == pytest.approx(0)
    assert scores["AP1"].g == tuple((b+c)/2-a for a,b,c in zip(*(f.q for f in scores.values())))
    assert predictor.predict(obs, "M1") == scores
    assert predictor.branches == 6 and obs == before


def test_forced_and_commitments():
    s = Scenario([EdgeDevice("E", 2), ProductionMachine("M")], [
        Order(k, 0, [Task(k, "E", d)]) for k,d in zip("ABC", [1, 2, 5])
    ] + [Order("p", 0, [Task("p", "M", 4)])])
    obs = SchedulingEnv().reset(scenario=s)
    p = Predictor()
    assert p.predict(obs, "M")["p"].valid == p.branches == 0
    fixed = (Action("M","p"), Action("E","B"))
    result = p.predict(obs, "E", fixed)
    assert set(result) == {"A", "C"}
    assert result["A"].q == (0, 1, 13)
    assert result["C"].q == (0, 2, 14)
    assert p.branches == 2
    assert result["A"].g == (0, 1, 1)
    assert p.predict(obs, "E", fixed+(Action("E","A"),)) == {}


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_queues_against_real_deterministic_replay(topology):
    _, s = generate(0, topology=topology, orders=4, cv=0, capacity=1)
    s = replace(s, orders=[replace(o, arrival=0) for o in s.orders])
    obs = SchedulingEnv().reset(scenario=s)
    for k, forecast in predict(obs, "M1").items():
        env = SchedulingEnv()
        env.reset(scenario=s)
        next_obs, _, done, *_ = env.step([Action("M1", k)])
        while not done:
            next_obs, _, done, *_ = env.step(dispatch(next_obs))
        trace = env.export_schedule()
        qp, qc = [sum(r["start"]-r["ready"] for r in trace if r["kind"] == kind)
                  for kind in "PC"]
        assert forecast.q == pytest.approx((qp, qc, env.get_metrics()["total_flow"]))


def test_running_and_hidden_future():
    def case(sample, future):
        s = Scenario([EdgeDevice("E",1), ProductionMachine("M")],
                     [Order("c",0,[Task("c","E",2,(),.3,sample)])] +
                     [Order(k,1,[Task(k,"M",d), Task(k+"c","E",2,(k,))])
                      for k,d in zip("ab", [2,4])] + future)
        env = SchedulingEnv()
        obs = env.reset(scenario=s)
        obs, *_ = env.step(dispatch(obs))
        initial = deepcopy(env.export_schedule())
        scores = predict(obs, "M")
        assert env.export_schedule() == initial and env.get_observation() == obs
        return scores
    assert case(2,[]) == case(200,[Order("z",2,[Task("z","M",50)])])


def test_invalid_prediction_logs_and_raises(tmp_path):
    obs = SchedulingEnv().reset(scenario=s00())
    with pytest.raises(KeyError):
        Predictor(tmp_path).predict(obs, "M1", [Action("M1","unknown")])
    assert "unknown" in next(tmp_path.glob("*.json")).read_text()


def test_generation_and_isolation():
    assert rate("join") == pytest.approx(.8/8.75)
    assert rate("branch",capacity=1) == pytest.approx(.8/17.5)
    assert rate("serial",multiplier=1) == pytest.approx(.8/6)
    assert rate("serial",machines=1) == pytest.approx(.8/24)
    assert len({digest(generate(0,p)[1]) for p in ("train","validation","diagnostic")}) == 3
    with pytest.raises(ValueError):
        generate(0, "test")
    assert {generate(i,orders=1)[0] for i in range(30)} == set(TOPOLOGIES)
    _, a = generate(3)
    assert a == generate(3)[1]
    _, b = generate(3, multiplier=1)
    assert len(a.orders) == 30 and a.orders[0].arrival == 0
    for o1, o2 in zip(a.orders, b.orders):
        assert len(o1.tasks) == 7
        for x,y in zip(o1.tasks, o2.tasks):
            factor = 2.5 if x.cv else 1
            assert x.mean == factor*y.mean
            assert x.duration == pytest.approx(factor*y.duration)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_v2_constraints(topology):
    _, scenario = generate(1,topology=topology)
    env, steps, _ = run(scenario)
    assert len(env.export_schedule()) == 210
    assert math.isclose(sum(s["reward"] for s in steps), -30*env.get_metrics()["mft"])
    rows = {row["task"]:row for row in env.export_schedule()}
    for o in scenario.orders:
        for t in o.tasks:
            row = rows[t.id]
            assert row["start"] >= max([o.arrival]+[rows[p]["finish"] for p in t.predecessors])
            assert row["finish"]-row["start"] == pytest.approx(t.duration)
    for r in scenario.resources:
        used = 0
        for _,delta in sorted((row[key],delta) for row in rows.values() if row["resource"]==r.id
                              for key,delta in (("start",1),("finish",-1))):
            used += delta
            assert 0 <= used <= r.capacity
