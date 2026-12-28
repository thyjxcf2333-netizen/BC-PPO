"""Paired synthetic evaluation on diagnostic root 9401. No formal tests."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np
import torch

from baselines.rules import RULES, Rule
from coupling.features import VARIANTS
from experiments.scenarios import config, TOPOLOGIES
from experiments.common import cases, evaluate, code_hash, write_json
from models.policy import Policy
from scripts.acceptance import write_csv


def ccg(reference, candidate):
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(candidate):
        raise ValueError("expected finite MFT and positive reference")
    return 100*(reference-candidate)/reference


def read_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, cfg, count, modes=RULES+VARIANTS):
    keys = [(t,i) for t in TOPOLOGIES for i in range(count)]
    data = {mode:{} for mode in modes}
    ids = {}
    for r in rows:
        key = (r["topology"], int(r["instance"]))
        col = data[r["mode"]]
        if (key in col or r["status"] != "ok" or
                ids.setdefault(key,r["sha256"]) != r["sha256"]):
            raise ValueError("incomplete, unpaired or duplicate results")
        col[key] = float(r["mft"])
    if any(set(x)!=set(keys) for x in data.values()):
        raise ValueError("missing instance")
    values = np.array([[data[m][k] for k in keys] for m in modes])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("invalid MFT")
    # Reuse each stratified draw for all paired modes.
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(count,size=(cfg["bootstrap"],len(TOPOLOGIES),count))
    draws += np.arange(len(TOPOLOGIES))[None,:,None]*count
    means = values.mean(1)
    boot = np.stack([x[draws].mean((1,2)) for x in values])
    summary = []
    for mode,avg,b in zip(modes,means,boot):
        lo,hi = np.percentile(b,[2.5,97.5])
        summary.append(dict(mode=mode,instances=len(keys),mft=avg,lo=lo,hi=hi))
    contrasts = []
    ref = modes.index("Independent")
    for key,label in [("BC","CCG"),("Lookahead","Lookahead vs Independent")]:
        i = modes.index(key)
        lo,hi = np.percentile(100*(boot[ref]-boot[i])/boot[ref],[2.5,97.5])
        contrasts.append(dict(comparison=label,percent=ccg(means[ref],means[i]),lo=lo,hi=hi))
    return summary,contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/v2/dev.yaml")
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--rules-only",action="store_true")
    parser.add_argument("--reuse-rules",type=Path)
    parser.add_argument("--summarize-only",action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    torch.set_num_threads(cfg["threads"])
    count = 1 if args.smoke else cfg["diagnostic_per_topology"]
    out = args.out
    if not args.summarize_only:
        out.mkdir(exist_ok=False,parents=True)
        instances = list(cases(cfg,"diagnostic",count))
        manifest = dict(config=cfg,root=9401,code=code_hash(),synthetic=True,
                        cases=[row[:3] for row in instances],checkpoints={})
        write_json(out/"manifest.json",manifest)
        for top,i,_,scenario in instances:
            (out/f"{top}-{i}.json").write_bytes(scenario.to_json().encode())
        modes = RULES if args.rules_only else RULES+VARIANTS
        for mode in modes:
            path = out/f"{mode}.csv"
            step,checkpoint = 0,""
            if mode in RULES:
                if args.reuse_rules:
                    src = args.reuse_rules
                    meta = json.loads((src/"manifest.json").read_text())
                    if meta["code"]!=manifest["code"] or meta["config"]!=cfg:
                        raise ValueError("cannot reuse incompatible rule evaluations")
                    path.write_bytes((src/path.name).read_bytes())
                    continue
                model = Rule(mode,out/"failures")
            else:
                root = args.runs/mode
                meta = json.loads((root/"manifest.json").read_text())
                result = json.loads((root/"completed.json").read_text())
                budget = cfg["smoke_events" if args.smoke else "dev_events"]
                if (result["events"] != budget or meta["config"] != cfg or
                        meta["smoke"] != args.smoke or meta["code"]!=manifest["code"]):
                    raise ValueError("incomplete or incompatible training")
                best = root/"best.pt"
                checkpoint = sha256(best.read_bytes()).hexdigest()
                saved = torch.load(best,map_location="cpu",weights_only=False)
                step = saved["state"]["events"]
                if saved["mode"] != mode or step!=result["best_event"] or saved["code"]!=meta["code"]:
                    raise ValueError("invalid checkpoint")
                model = Policy(mode,cfg,errors=out/"failures")
                model.load_state_dict(saved["model"])
                model.eval()
                manifest["checkpoints"][mode] = dict(event=step,sha256=checkpoint)
                write_json(out/"manifest.json",manifest)
            print(mode,evaluate(model,instances,path,step,checkpoint),flush=True)
    if not args.rules_only:
        rows = [row for mode in RULES+VARIANTS for row in read_rows(out/f"{mode}.csv")]
        summary,contrasts = summarize(rows,cfg,count)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"contrasts.csv",contrasts)
        print(contrasts)


if __name__ == "__main__":
    main()
