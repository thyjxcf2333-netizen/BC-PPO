"""Read-only training archive checks. No training or environment interaction."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

MODES = ("Independent","Lookahead","BC")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(path):
    with path.open(encoding="utf8",newline="") as handle:
        return list(csv.DictReader(handle))


def identity(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(root):
    report, hashes, curves = {}, {}, []
    train_ids, val_ids = {}, {}
    shared = None
    for mode in MODES:
        folder = root/mode
        meta = json.loads((folder/"manifest.json").read_text())
        done = json.loads((folder/"completed.json").read_text())
        cfg = meta["config"]
        budget = cfg["dev_events"]
        rollout = cfg["ppo"]["rollout"]
        signature = (cfg,meta["code"],meta["parameters"])
        if shared is None:
            shared = signature
        check(shared == signature and not meta["smoke"] and cfg["seed"] == 42,"nonpaired config")
        train = rows(folder/"training.csv")
        episodes = rows(folder/"episodes.csv")
        val = rows(folder/"validation.csv")
        check(done["status"]=="ok" and done["events"]==budget and len(episodes)==done["episodes"],mode)
        check(len(train)==math.ceil(budget/rollout),"batch count")
        cursor, threshold = 0, cfg["validation_interval"]
        expected = {}
        for r in train:
            check(int(r["steps"]) == min(rollout,budget-cursor),"short rollout")
            cursor += int(r["steps"])
            check(int(r["events"]) == cursor,"event count")
            check(all(math.isfinite(float(x)) for x in r.values() if x),"invalid training field")
            validate = cursor >= threshold or cursor==budget
            check(bool(r["validation_mft"])==validate,"validation cadence")
            if validate:
                expected[cursor] = float(r["validation_mft"])
                threshold += cfg["validation_interval"]
        check(cursor==budget,"budget")
        by_step = defaultdict(dict)
        for r in val:
            step = int(r["step"])
            key = (r["topology"],int(r["instance"]))
            check(r["status"]=="ok" and key not in by_step[step],"failed or duplicate validation")
            check(val_ids.setdefault(key,r["sha256"])==r["sha256"],"unpaired validation")
            by_step[step][key] = float(r["mft"])
        check(by_step.keys()==expected.keys(),"missing validation")
        for step,mean in expected.items():
            x = by_step[step]
            check(len(x)==3*cfg["validation_per_topology"],"validation count")
            check(math.isclose(math.fsum(x.values())/len(x),mean,rel_tol=1e-12),"validation mean")
            curves.append(dict(mode=mode,events=step,mft=mean))
        check(min(expected,key=expected.get)==done["best_event"],"checkpoint selection")
        check(expected[done["best_event"]]==done["validation_mft"],"selected score")
        for i,r in enumerate(episodes):
            check(int(r["episode"])==i and r["status"]=="ok","incomplete episode")
            check(train_ids.setdefault(i,r["sha256"])==r["sha256"],"nonpaired training stream")
        report[mode] = dict(episodes=len(episodes),events=cursor,params=meta["parameters"],
                            best_event=done["best_event"],best_mft=done["validation_mft"],
                            final_mft=expected[cursor],validations=len(expected),
                            actor_events=sum(int(r["actor_events"]) for r in train),
                            prediction_s=math.fsum(float(r["prediction_s"]) for r in train),
                            forecasts=sum(int(r["forecasts"]) for r in train),
                            max_replay_error=max(float(r["replay_error"]) for r in train))
        for f in ("manifest.json","completed.json","training.csv","episodes.csv","validation.csv",
                  "final.pt","latest.pt","best.pt"):
            hashes[f"{mode}/{f}"] = identity(folder/f)
    check(not set(train_ids.values()).intersection(val_ids.values()),"training-validation overlap")
    return report, hashes, curves


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    report, hashes, curves = audit(args.runs)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"validation_curve.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(curves)
    (args.out/"training_index.json").write_text(json.dumps(dict(runs=report,sha256=hashes),
                                    indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))
