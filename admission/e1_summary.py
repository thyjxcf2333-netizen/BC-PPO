"""Paired development estimates. Resample whole blocks, never individual DAG nodes."""
from math import sqrt
from statistics import fmean
import numpy as np
from .entities import check
from .supply import METHODS, rng, BOOTSTRAP


def aggregate(cfg, rows, outcomes, scores, out):
    from .e1 import write
    n = cfg["blocks"]
    draws = rng(cfg, BOOTSTRAP, 0).integers(0, n, (cfg["bootstrap"], n))

    def ci(values):
        return np.percentile(np.array(values)[draws].mean(1), (2.5,97.5))

    def select(data, condition, method=None):
        group = sorted([r for r in data if r["condition"] == condition and
                        (not method or r["method"] == method)], key=lambda r:r["block"])
        check([r["block"] for r in group] == list(range(n)), "bad block keys")
        return group

    totals, predictions, calibration, contrasts = [], [], [], []
    for name in cfg["conditions"]:
        group = select(rows, name)
        lo, hi = ci([r["miss"] for r in group])
        row = dict(condition=name, blocks=n, miss=fmean(r["miss"] for r in group), lo=lo, hi=hi)
        for k in ("jobs","delivered","capacity_flag","critical_flag","flagged","any_failure",
                  "false_alarm","unflagged_failure","critical_ids","wrong_ids"):
            row[k] = sum(r[k] for r in group)
        for k in ("nominal_load","accessible_load","mean_D","mean_E","sd_D","sd_E","corr"):
            vals = [r[k] for r in group if r[k] is not None]
            row[k] = fmean(vals) if vals else None
        totals.append(row)
        for method in METHODS:
            sub = select(scores, name, method)
            brier = [r["brier"] for r in sub]
            low, high = ci(brier)
            p = dict(condition=name, method=method, brier_lo=low, brier_hi=high)
            for k in ("predicted","observed","brier","mae","crps","energy","alarm_p"):
                p[k] = fmean(r[k] for r in sub)
            p["rmse"] = sqrt(fmean(r["mse"] for r in sub))
            bins = [[] for _ in range(5)]
            for r in outcomes:
                if r["condition"] == name:
                    bins[min(4,int(5*r[method]))].append((r[method],r["missed"]))
            gap = 0
            for j, entries in enumerate(bins):
                if entries:
                    pred, actual = map(fmean, zip(*entries))
                    calibration.append(dict(condition=name, method=method, lower=j/5, upper=(j+1)/5,
                                            count=len(entries), predicted=pred, observed=actual))
                    gap += len(entries)*abs(pred-actual)
            p["ece"] = gap/row["jobs"]
            predictions.append(p)
        for ref in METHODS[:2]:
            for metric in ("brier","energy"):
                diff = [x[metric]-y[metric] for x,y in zip(select(scores,name,"joint"),
                                                           select(scores,name,ref), strict=True)]
                low, high = ci(diff)
                contrasts.append(dict(condition=name, metric=metric, reference=ref,
                                      joint_minus_reference=fmean(diff), lo=low, hi=high))
    pairs = []
    for label, (a,b) in cfg["pairs"].items():
        differences = [y["miss"]-x["miss"] for x,y in zip(select(rows,a),select(rows,b),strict=True)]
        low, high = ci(differences)
        pairs.append(dict(pair=label, first=a, second=b, miss_delta=fmean(differences), lo=low, hi=high))
    for filename, table in [("summary",totals),("paired",pairs),("scores",predictions),
                            ("calibration",calibration),("forecast_deltas",contrasts)]:
        write(out/(filename+".csv"),table)
