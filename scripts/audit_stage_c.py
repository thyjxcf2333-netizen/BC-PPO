"""Recompute C risk estimates from stored pairs, without importing the simulator."""
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from hashlib import sha256
from math import comb, isclose
import csv
import json
import lzma
import sys


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    for f, digest in manifest["files"].items():
        require(sha256((folder/f).read_bytes()).hexdigest() == digest, f)
    cfg = manifest["config"]
    limits = cfg["limits"]
    k = limits["samples"]
    with (folder/"timing.csv").open() as f:
        times = list(csv.DictReader(f))
    with (folder/"blocks.csv").open() as f:
        blocks = list(csv.DictReader(f))
    gaps = [abs(float(b["raw_capacity_gap"])) for b in blocks]
    print("ledger float gaps", sum(x != 0 for x in gaps), "max", max(gaps))
    with lzma.open(folder/"decisions.jsonl.xz","rt") as f:
        rows = [json.loads(line) for line in f]
    for d, t in zip(rows,times,strict=True):
        require(all(str(d[i]) == t[i] for i in ("regime","load","block","delay","request")), "keys")
        require(int(t["total_ns"]) >= int(t["elapsed_ns"]) >= sum(int(t[i+"_ns"]) for i in
                ("forecast","screening","reject","accept","summary")), "timing")
        risk = d["risk"]
        rid = d["request"]
        old = risk["incumbents"]
        pairs = d["pairs"]
        m = 1+3*len(old)
        require(risk["m"] == m and len(pairs) == len(d["paths"]) == len(d["screens"]) == k, rid)
        require(all(a[rid] == 0 and set(a) == set(b) == set(old)|{rid} for a,b in pairs), rid)
        require(sum(sum(b.values())-sum(a.values()) for a,b in pairs)/k == risk["delta_u"], rid)

        def check_prob(record, count):
            require(count/k == record["estimate"], "estimate")
            p = record["upper"]
            if count == k:
                require(p == 1, "endpoint")
            else:
                cdf = sum(comb(k,j)*p**j*(1-p)**(k-j) for j in range(count+1))
                require(isclose(cdf, limits["alpha"]/m, rel_tol=1e-10), "upper")
        check_prob(risk["q_new"],sum(b[rid] == 0 for _,b in pairs))
        allow = risk["delta_u"] > 0 and risk["q_new"]["upper"] <= limits["new"]
        for i, r in old.items():
            check_prob(r["g"],sum(a[i] > b[i] for a,b in pairs))
            check_prob(r["q0"],sum(a[i] == 0 for a,_ in pairs))
            check_prob(r["q1"],sum(b[i] == 0 for _,b in pairs))
            allow &= (r["g"]["upper"] <= limits["damage"] and
                      max(r["q0"]["upper"],r["q1"]["upper"]) <= limits["warning"])
        require(d["accepted"] == (allow and t["over_budget"] == "False") ==
                (d["status"] != "rejected"), "policy")
        loc = d["local"]
        require(set(loc["harmed"]) == {i for i in old if loc["reject"][i] > loc["accept"][i]}, "harm")
        require(loc["gain"] == sum(loc["accept"].values())-sum(loc["reject"].values()), "gain")
    print("PASS", len(rows), "decisions", len(rows)*k, "pairs")
    for delay in cfg["delays_s"]:
        part = [r for r in rows if r["delay"] == delay]
        reasons = Counter(t.split(":")[0] for r in part for t in r["risk"]["reasons"])
        print("delay",delay,"reasons (overlap)",dict(reasons))
        print("pool=1",sum(r["support"]["pool"] == 1 for r in part),
              "backoff",sum(bool(r["support"]["skipped"]) for r in part))
        for accept in (True,False):
            group = [r for r in part if r["accepted"] == accept]
            gains = Counter(r["local"]["gain"] for r in group)
            print("accepted",accept,"local gains",dict(gains))
            if group:
                print("new predicted/realized", fmean(r["risk"]["q_new"]["estimate"] for r in group),
                      fmean(1-r["local"]["accept"][r["request"]] for r in group))
            exposures = [(v["g"]["estimate"],i in r["local"]["harmed"])
                         for r in group for i,v in r["risk"]["incumbents"].items()]
            if exposures:
                p,h = zip(*exposures)
                print("incumbent exposures",len(h),"harm predicted/realized",fmean(p),sum(h),fmean(h))
    print("median ms", {m: round(median(int(r[m+"_ns"]) for r in times)/1e6,3)
                         for m in ("forecast","screening","reject","accept","summary","total")})


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
