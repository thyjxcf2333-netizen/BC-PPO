"""Replay the exact saved development instances, even across OS/libm changes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import torch
import numpy as np

from baselines.rules import RULES, Rule
from coupling.features import VARIANTS
from environment.entities import Scenario
from experiments.common import code_hash, evaluate, write_json
from experiments.scenarios import config, TOPOLOGIES
from evaluate import summarize, read_rows
from models.policy import Policy
from scripts.acceptance import write_csv


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_instances(folder, cfg):
    meta = load_json(folder/"manifest.json")
    if meta["config"] != cfg or meta["root"] != 9401 or meta["code"] != code_hash():
        raise ValueError("development dataset configuration mismatch")
    count = cfg["diagnostic_per_topology"]
    expected = [(t,i) for t in TOPOLOGIES for i in range(count)]
    if [(t,i) for t,i,_ in meta["cases"]] != expected:
        raise ValueError("unexpected instance list")
    for topology,i,expected_digest in meta["cases"]:
        raw = (folder/f"{topology}-{i}.json").read_bytes()
        if sha256(raw).hexdigest() != expected_digest:
            raise ValueError(f"corrupt input {topology}/{i}")
        yield topology,i,expected_digest,Scenario.from_json(raw)


def selected_model(mode, folder, cfg, output):
    run = load_json(folder/"manifest.json")
    done = load_json(folder/"completed.json")
    if (run["smoke"] or run["config"] != cfg or run["mode"] != mode or
            run["code"] != code_hash() or done["status"] != "ok" or
            done["events"] != cfg["dev_events"]):
        raise ValueError("incompatible development run")
    val = [r for r in read_rows(folder/"training.csv") if r["validation_mft"]]
    chosen = min(val,key=lambda r:(float(r["validation_mft"]),int(r["events"])))
    best = folder/"best.pt"
    # Only load locally trained, trusted checkpoints after archive verification.
    state = torch.load(best,map_location="cpu",weights_only=False)
    step = state["state"]["events"]
    if (state["mode"] != mode or step != done["best_event"] or step != int(chosen["events"])
            or state["config"] != cfg or state["code"] != run["code"]):
        raise ValueError("selected checkpoint mismatch")
    model = Policy(mode,cfg,errors=output/"failures")
    model.load_state_dict(state["model"])
    model.eval()
    return model,step,sha256(best.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/v2/dev.yaml")
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--instances",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    torch.set_num_threads(cfg["threads"])
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    cases = list(read_instances(args.instances,cfg))
    meta = dict(code=code_hash(),config=cfg,synthetic=True,root=9401,checkpoints={},
                system=platform.system(),python=platform.python_version(),torch=torch.__version__,
                numpy=np.__version__,device="cpu",cases=[x[:3] for x in cases])
    write_json(out/"manifest.json",meta)
    paired = []
    for mode in RULES+VARIANTS:
        if mode in RULES:
            model,step,digest = Rule(mode,out/"failures"),0,""
        else:
            model,step,digest = selected_model(mode,args.runs/mode,cfg,out)
            meta["checkpoints"][mode] = dict(event=step,sha256=digest)
            write_json(out/"manifest.json",meta)
        path = out/f"{mode}.csv"
        print(mode,evaluate(model,cases,path,step,digest),flush=True)
        paired.extend(read_rows(path))
    means,contrasts = summarize(paired,cfg,cfg["diagnostic_per_topology"])
    write_csv(out/"summary.csv",means)
    write_csv(out/"contrasts.csv",contrasts)
    print(contrasts,flush=True)


if __name__ == "__main__":
    main()
