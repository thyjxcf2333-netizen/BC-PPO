"""Independent proof checker. Count choices from observations, replay each edge."""
from collections import defaultdict
from copy import deepcopy
from math import comb, prod

from environment.observation import Action
from environment.scheduler_env import SchedulingEnv


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(scenario, proof):
    """Return the optimal trace only after checking the entire tree."""
    require(proof["domain"] == "offline_non_delay" and proof["exact"] is True
            and proof["stop"] == "exhausted", "incomplete search")
    tree = proof["tree"]
    require(len(tree) == proof["nodes"] > 0 and tree[0] == dict(parent=None, action=[]), "root")
    children = defaultdict(list)
    for i, row in enumerate(tree[1:], 1):
        parent = row["parent"]
        require(type(parent) is int and 0 <= parent < i, "parent")
        children[parent].append(i)
    leaves = {}
    winner = None

    def replay(i, env, obs, done):
        nonlocal winner
        if done:
            require(not children[i], "terminal has children")
            metrics = env.get_metrics()
            require(metrics["mft"] == tree[i].get("mft"), "leaf value")
            leaves[i] = metrics["mft"]
            if i == proof["best_leaf"]:
                winner = env
            return
        require("mft" not in tree[i], "premature terminal")
        required = prod(comb(r.ready_count, min(r.free, r.ready_count)) for r in obs.resources)
        require(len(children[i]) == required, f"missing or excess branches at node {i}")
        seen = set()
        for child in children[i]:
            key = tuple(sorted(tuple(pair) for pair in tree[child]["action"]))
            require(key and key not in seen, "duplicate or empty joint action")
            seen.add(key)
            branch = deepcopy(env)
            next_obs, _, end, cut, _ = branch.step(tuple(Action(*pair) for pair in key))
            require(not cut, "truncated replay")
            replay(child, branch, next_obs, end)

    root = SchedulingEnv()
    replay(0, root, root.reset(scenario=scenario), False)
    require(len(leaves) == proof["leaves"] > 0 and winner is not None, "leaf count")
    require(min(leaves.values()) == leaves[proof["best_leaf"]] == proof["optimal_mft"]
            == proof["incumbent_mft"], "minimum")
    return winner
