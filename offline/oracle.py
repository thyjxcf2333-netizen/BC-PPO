"""Small-instance offline oracle for the non-delay feasible set only."""
from copy import deepcopy
from itertools import combinations
from math import isfinite
from time import monotonic

from environment.scheduler_env import SchedulingEnv


def joint_actions(env):
    """Lazy Cartesian product of unordered subsets, one per bound resource."""
    free = {r.id: r.free for r in env.get_observation().resources}
    groups = tuple(env.get_feasible_actions().items())

    def visit(i, prefix):
        if i == len(groups):
            yield prefix
            return
        rid, ready = groups[i]
        for subset in combinations(ready, min(free[rid], len(ready))):
            yield from visit(i + 1, prefix + subset)

    if groups:
        yield from visit(0, ())


class _Limit(Exception):
    pass


def solve(scenario, *, max_tasks=28, max_nodes=50000, seconds=30):
    """Each node stores its parent and incoming action. No merging or pruning."""
    if (type(max_tasks) is not int or not 1 <= max_tasks <= 64 or
            type(max_nodes) is not int or max_nodes < 1 or not isfinite(seconds) or seconds <= 0):
        raise ValueError("invalid search limits")
    tree = []
    report = dict(domain="offline_non_delay", exact=False, stop="task_limit",
                  nodes=0, leaves=0, incumbent_mft=None, optimal_mft=None, best_leaf=None,
                  budget=dict(max_tasks=max_tasks, max_nodes=max_nodes, seconds=seconds), tree=tree)
    if sum(len(o.tasks) for o in scenario.orders) > max_tasks:
        return report
    deadline = monotonic() + seconds

    def check_time():
        if monotonic() >= deadline:
            raise _Limit("time_limit")

    def search(env, parent=None, action=()):
        check_time()
        if len(tree) >= max_nodes:
            raise _Limit("node_limit")
        node = len(tree)
        record = dict(parent=parent, action=[[a.resource, a.task] for a in action])
        tree.append(record)
        if parent is not None:
            env = deepcopy(env)
            _, _, done, cut, _ = env.step(action)
            if cut:
                raise RuntimeError("truncated search")
            if done:
                value = env.get_metrics()["mft"]
                record["mft"] = value
                report["leaves"] += 1
                if report["best_leaf"] is None or value < report["incumbent_mft"]:
                    report.update(incumbent_mft=value, best_leaf=node)
                return
        count = 0
        for joint in joint_actions(env):
            search(env, node, joint)
            count += 1
        if not count:
            raise RuntimeError("nonterminal state without dispatch choices")

    env = SchedulingEnv()
    env.reset(scenario=scenario)
    try:
        search(env)
        check_time()
    except _Limit as limit:
        report["stop"] = str(limit)
    else:
        report.update(stop="exhausted", exact=True, optimal_mft=report["incumbent_mft"])
    report["nodes"] = len(tree)
    return report
