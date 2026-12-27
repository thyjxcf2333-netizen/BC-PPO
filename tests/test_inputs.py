import pytest
import numpy as np
from environment.entities import Order, Task, Scenario, ProductionMachine, EdgeDevice
from environment.generator import generate, arrival_rate, arrival_times


def test_cycle_and_missing():
    with pytest.raises(ValueError, match="cycle"):
        Order("a", 0, [Task("a", "m", 1, ["b"]), Task("b", "m", 1, ["a"])])
    with pytest.raises(ValueError, match="unknown"):
        Order("a", 0, [Task("a", "m", 1, ["b"])])


def test_invalid_inputs():
    for factory in (lambda: EdgeDevice("x", 0), lambda: Task("a", "M", float("nan")),
                    lambda: generate(cv=-1), lambda: generate(orders=0),
                    lambda: generate(orders=2, arrival="specified", times=[2, 1])):
        with pytest.raises(ValueError):
            factory()
    with pytest.raises(ValueError):
        Scenario([ProductionMachine("M")], [Order("a", 0, [Task("x", "M", 1, (), .2, 2)])])


def test_rate_and_binding():
    assert arrival_rate() == .1
    assert arrival_rate(topology="branch", capacity=1) == pytest.approx(.8/7)
    for o in generate().orders:
        assert len(o.tasks) in (5, 7, 9)
        for i, t in enumerate(o.tasks):
            if i % 2:
                assert t.resource == f"E{1+i//2%2}" and 1 <= t.mean <= 6
            else:
                assert t.resource == f"M{1+i//2%4}" and 2 <= t.mean <= 10


def test_arrivals():
    assert [o.arrival for o in generate(orders=3, arrival="specified", times=[2, 2, 3]).orders] == [2, 2, 3]
    assert [o.arrival for o in generate(orders=3, arrival="fixed").orders] == [0, 10, 20]
    class Probe:
        def exponential(self, scale):
            return scale
    assert arrival_times(Probe(), 4, 2, "piecewise") == pytest.approx([0, 1, 4/3, 5/3])


def test_streams_and_round_trip():
    a = generate()
    assert a == generate() == Scenario.from_json(a.to_json())
    assert generate(instance=1) != a
    assert generate(purpose=2) == generate(123, purpose=2) != generate(purpose=3)
    assert generate(stage=2, purpose=2) != generate(purpose=2)
    assert [o.tasks for o in a.orders] == [o.tasks for o in generate(rho=.5).orders]
    assert all(t.duration == t.mean for o in generate(cv=0).orders for t in o.tasks)
    sample = a.orders[0].tasks[1]
    v = np.log1p(.2**2)
    rng = np.random.default_rng(np.random.SeedSequence([42, 1, 1, 101, 0, 3], spawn_key=(1, 1)))
    assert sample.duration == pytest.approx(sample.mean * rng.lognormal(-v/2, np.sqrt(v)))
