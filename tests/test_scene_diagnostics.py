from dataclasses import replace
from math import log, log1p, sqrt
from types import SimpleNamespace

import pytest

from experiments import scenarios
from scene_diagnostics.generate import config, generate, calibration, inverse_clock, IDS
from scene_diagnostics.measure import inspect_event, summarize


def test_seed_lock_and_isolation():
    cfg = config()
    assert cfg["root"] not in {42, 123, 2025, 9101, 9201, 9401}
    assert generate(cfg, "S5", 1) == generate(cfg, "S5", 1)
    assert generate(cfg, "S5", 1) != generate(cfg, "S5", 2)
    with pytest.raises(ValueError):
        generate(dict(cfg, root=9201), "S5", 1)


@pytest.mark.parametrize("index", [0, 13, 29])
def test_s1_matches_v2_with_new_root(monkeypatch, index):
    # Use the reference generator only under the new diagnostic namespace.
    monkeypatch.setitem(scenarios.PURPOSES, "scene_check", (9402, 3))
    cfg = config()
    case, templates = generate(cfg, "S1", index)
    top = scenarios.TOPOLOGIES[index % 3]
    _, original = scenarios.generate(index//3, "scene_check", top)
    assert templates == [top]*30 and case.to_json() == original.to_json()
    larger, _ = generate(cfg, "S1a", index)
    assert case.orders == larger.orders[:30] and len(larger.orders) == 60


@pytest.mark.parametrize("name", IDS)
def test_capacity_load_and_binding(name):
    cfg = config()
    spec = cfg["scenes"][name]
    alt = name not in ("S1", "S1a")
    c = calibration(spec)
    slots = c["work_per_slot"]
    assert [slots[r] for r in ("M1", "M2", "M3", "M4")] == [6]*4
    assert [slots[r] for r in ("E1", "E2")] == pytest.approx([6.0375]*2 if alt else [8.75, 4.375])
    assert c["rate"] == pytest.approx(.9/6.0375 if alt else .8/8.75)
    assert max(c["nominal_load"].values()) == pytest.approx(spec["rho"])
    case, templates = generate(cfg, name, 0)
    assert len(case.orders) == (30 if name == "S1" else 60)
    assert [r.capacity for r in case.resources] == [1]*4 + [2]*2
    assert case.orders[0].arrival == 0
    assert all(a.arrival < b.arrival for a,b in zip(case.orders, case.orders[1:]))
    assert len(set(templates)) == (3 if name in ("S3", "S4", "S5") else 1)
    for i, (o, t) in enumerate(zip(case.orders, templates)):
        assert len(o.tasks) == 7
        for job in o.tasks:
            k = job.id[len(o.id):]
            assert job.predecessors == tuple(o.id+p for p in scenarios.GRAPHS[t][k])
            if k[0] == "P":
                assert job.resource == "M"+k[1:] and job.cv == 0
            else:
                e = 1 if k in ("C1", "C3") else 2
                assert job.resource == "E"+str(3-e if alt and i%2 else e)
                assert job.cv == (.5 if name == "S5" else .2)


@pytest.mark.parametrize("u,expected", [(0, 0), (32, 20), (64, 40), (68, 50),
                                         (80, 80), (112, 100), (232, 220)])
def test_intensity_inverse(u, expected):
    assert inverse_clock(u, config()) == pytest.approx(expected)


def test_burst_clock_and_cv_only():
    cfg = config()
    (a, ta), (b, tb), (c, tc) = [generate(cfg, n, 8) for n in ("S3", "S4", "S5")]
    assert ta == tb == tc
    for x, y, z in zip(a.orders, b.orders, c.orders):
        assert inverse_clock(x.arrival, cfg) == y.arrival == z.arrival
        assert x.tasks == y.tasks
        for r, s in zip(y.tasks, z.tasks):
            assert replace(r, cv=s.cv, sample=s.sample) == s
            if r.cv:
                def normal(t):
                    v = log1p(t.cv**2)
                    return (log(t.duration/t.mean)+v/2)/sqrt(v)
                assert normal(r) == pytest.approx(normal(s), abs=1e-12)


def test_competition_snapshot():
    def res(k, ready, free):
        return SimpleNamespace(id=k, kind="P" if k.startswith("M") else "C",
                               ready_count=ready, free=free)
    counts, hits = inspect_event([res("E1", 2, 2), res("M2", 9, 0), res("M3", 1, 1)])
    assert not hits and counts["any"] == 0 and counts["P_queue"] == 10
    counts, hits = inspect_event([res("E1", 3, 2), res("M1", 2, 1), res("E2", 4, 1)])
    assert counts["both"] == counts["any"] == counts["P"] == counts["C"] == 1
    assert counts["C_contests"] == 2 and counts["C_candidates"] == 7 and counts["C_slots"] == 3
    assert hits[0] == ("C", "E1", 3, 2)
    counts, _ = inspect_event([res("E1", 4, 1), res("M1", 4, 0)])
    assert counts["C"] == 1 and not counts["both"] and counts["P"] == 0


def test_refuse_unpaired():
    rows = [dict(scene="S1", mode=m, index=0, sha256=m) for m in ("FIFO", "GreedyQO")]
    with pytest.raises(ValueError, match="different inputs"):
        list(summarize(rows, 1))
    with pytest.raises(ValueError, match="missing"):
        list(summarize([], 30))
