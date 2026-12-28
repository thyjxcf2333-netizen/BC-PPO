"""Archival and evaluation helpers shared by training and paired comparisons."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import generate, digest, TOPOLOGIES


def code_hash():
    h = sha256()
    for root in ("algorithms","baselines","environment","coupling","experiments","models","."):
        for path in sorted(Path(root).glob("*.py")):
            h.update(path.as_posix().encode())
            h.update(path.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def head():
    result = subprocess.run(["git","rev-parse","HEAD"], text=True, capture_output=True)
    return result.stdout.strip() or None


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def append(path, row):
    header = not path.exists()
    with path.open("a",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
        if header:
            w.writeheader()
        w.writerow(row)


def cases(cfg, purpose, count):
    for topology in TOPOLOGIES:
        for i in range(count):
            _,scenario = generate(i,purpose,topology,**cfg["scenario"])
            yield topology,i,digest(scenario),scenario


def play(model, scenario):
    env = SchedulingEnv()
    obs = env.reset(scenario=scenario)
    n,ret = 0,0.
    while True:
        actions,_ = model.act(obs,greedy=True)
        obs,reward,done,cut,info = env.step(actions)
        n += 1
        ret += reward
        if cut:
            raise RuntimeError("unexpected truncation")
        if done:
            break
    metrics = env.get_metrics()
    if not math.isclose(ret-info["pre_decision_cost"],-metrics["total_flow"],abs_tol=1e-8):
        raise AssertionError("reward identity")
    return n,metrics["mft"]


def evaluate(model, instances, path, step=0, checkpoint=""):
    values = []
    for topology, index, digest_id, scenario in instances:
        p = model.predictor
        before = p.branches,p.elapsed_ns
        start = perf_counter()
        row = dict(mode=model.mode, step=step, checkpoint=checkpoint, topology=topology,
                   instance=index, sha256=digest_id)
        try:
            n,value = play(model,scenario)
            values.append(value)
            row.update(status="ok",mft=value,events=n)
        except Exception as e:
            row.update(status=repr(e),mft="",events=0)
            raise
        finally:
            row.update(seconds=perf_counter()-start,branches=p.branches-before[0],
                       prediction_ns=p.elapsed_ns-before[1])
            append(path,row)
    return math.fsum(values)/len(values)
