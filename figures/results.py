"""Rebuild the paired comparisons from per-initialization scores, without refitting."""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import product
from math import isclose, isfinite
from statistics import fmean, stdev

LABELS = {
    "ORL": "ORL", "Flower17": "Flower17", "UCI": "UCI", "Image segmentation": "IS",
    "scene": "Scene", "MNIST-10k": "MNIST-10k", "ALOI": "ALOI", "AWA": "AWA",
}
DATASETS = tuple(LABELS)
METRICS = ("ACC", "NMI", "ARI")
MODES = ("own", "atV", "atT")
VARIANTS = ("V", "T")
SEEDS = (1, 2, 3, 4, 5)
# In a pair, V is always on the left, T is always on the right.
SETTING_SOURCE = {"own": ("V", "T"), "atV": ("V", "V"), "atT": ("T", "T")}
TOLERANCE = 1e-8


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def select(rows):
    """Seed 0 only. Occupied clusters first, CH second, lower candidate ID last."""
    by_method = defaultdict(dict)
    grid = {}
    cluster_counts = {}
    for r in rows:
        key = (r["dataset"], r["method"])
        index = int(r["candidate"])
        check(index not in by_method[key], f"Repeated candidate {key}, {index}")
        check(int(r["start"]) == 0 and isfinite(float(r["CH"])), f"Bad pilot {key}")
        check(1 < int(r["occupied"]) <= int(r["total"]), f"Bad occupancy {key}")
        config = tuple(float(r[name]) for name in ("alpha", "beta1", "beta2", "gamma"))
        check(all(map(isfinite, config)), f"Bad hyperparameters {key}, {index}")
        check(grid.setdefault(index, config) == config, f"Conflicting settings for {index}")
        total = int(r["total"])
        check(cluster_counts.setdefault(r["dataset"], total) == total, f"Cluster count mismatch {key}")
        by_method[key][index] = r
    check(len(set(grid.values())) == 18, "Expected 18 distinct parameter tuples")
    check(set(by_method) == set(product(DATASETS, VARIANTS)), "Incomplete candidate groups")
    choices = {}
    for d, k in product(DATASETS, VARIANTS):
        group = by_method[d, k]
        check(set(group) == set(range(18)), f"Expected 18 candidates for {d}, {k}")
        def rank(i):
            return int(group[i]["occupied"]), float(group[i]["CH"]), -i
        winner = max(group, key=rank)
        for i, r in group.items():
            check(str(i == winner) == r["selected"], f"Pilot selection mismatch for {d}, {k}")
        choices[d, k] = group[winner]
    return choices


def index_scores(rows, choices):
    """Index each physical fit once even when it belongs to multiple comparisons."""
    scores = {}
    for row in rows:
        d, k = row["dataset"], row["variant"]
        setting, seed = int(row["setting"]), int(row["seed"])
        key = d, k, setting, seed
        check(key not in scores, f"Repeated score {key}")
        check(1 < int(row["occupied"]) <= int(choices[d, k]["total"]), f"Bad occupancy {key}")
        check(isfinite(float(row["CH"])), f"Bad CH score {key}")
        for flag, source in (("own", k), ("atV", "V"), ("atT", "T")):
            expected = int(choices[d, source]["candidate"]) == setting
            check(row[flag] == str(expected), f"Inconsistent comparison flag {key}, {flag}")
        metrics = {m: float(row[m]) for m in METRICS}
        check(all(map(isfinite, metrics.values())), f"Non-finite value {key}")
        scores[key] = metrics
    expected_keys = {
        (d, k, int(choices[d, source]["candidate"]), seed)
        for d, k, source, seed in product(DATASETS, VARIANTS, VARIANTS, SEEDS)
    }
    check(set(scores) == expected_keys, "Missing or unexpected starts / settings")
    return scores


def contrasts(scores, choices):
    """Produce long-form paired scores and their mean differences and sample SDs."""
    pairs, summary = [], []
    for mode, metric, dataset in product(MODES, METRICS, DATASETS):
        v_id, t_id = (int(choices[dataset, source]["candidate"])
                      for source in SETTING_SOURCE[mode])
        vs = [scores[dataset, "V", v_id, i][metric] for i in SEEDS]
        ts = [scores[dataset, "T", t_id, i][metric] for i in SEEDS]
        differences = [v - t for v, t in zip(vs, ts)]
        key = dict(comparison=mode, metric=metric, dataset=dataset)
        for i, v, t in zip(SEEDS, vs, ts):
            pairs.append(dict(**key, seed=i, V_setting=v_id, T_setting=t_id,
                              V=v, T=t, difference=v - t))
        summary.append(dict(**key, V_mean=fmean(vs), V_sd=stdev(vs),
                            T_mean=fmean(ts), T_sd=stdev(ts),
                            difference=fmean(differences), diff_sd=stdev(differences),
                            wins=sum(x > TOLERANCE for x in differences),
                            ties=sum(abs(x) <= TOLERANCE for x in differences)))
    return pairs, summary


def verify(summary, reference):
    """The frozen reference is for checking only. Plot values come from contrasts()."""
    def key(r):
        return r["comparison"], r["metric"], r["dataset"]
    lookup = {key(r): r for r in reference}
    check(len(lookup) == len(reference) == len(summary), "Reference size mismatch")
    worst = 0.0
    for result in summary:
        r = lookup[key(result)]
        for column in ("V_mean", "V_sd", "T_mean", "T_sd", "difference",
                       "diff_sd", "wins", "ties"):
            x, y = result[column], float(r[column])
            check(isclose(x, y, rel_tol=0, abs_tol=1e-10),
                  f"Statistic differs: {key(r)}, {column}, {x}, {y}")
            worst = max(worst, abs(x - y))
        check(f"{result['difference']:+.2f}" == f"{float(r['difference']):+.2f}",
              f"Displayed difference differs: {key(r)}")
    return worst


def rebuild(data, out):
    choices = select(load(data / "candidates.csv"))
    scores = index_scores(load(data / "runs.csv"), choices)
    pairs, summary = contrasts(scores, choices)
    error = verify(summary, load(data / "reference.csv"))
    write(out / "selected.csv", list(choices.values()))
    write(out / "paired.csv", pairs)
    write(out / "summary.csv", summary)
    values = {(r["comparison"], r["metric"], r["dataset"]): r["difference"]
              for r in summary}
    plotted = []
    for mode, metric in (("own", "ACC"), ("own", "NMI"), ("own", "ARI"),
                         ("atV", "ACC"), ("atT", "ACC")):
        for d in DATASETS:
            diff = values[mode, metric, d]
            plotted.append(dict(figure="gaps" if mode == "own" else "settings",
                                comparison=mode, metric=metric, dataset=d,
                                display_name=LABELS[d], difference=diff, label=f"{diff:+.2f}"))
    write(out / "plot_points.csv", plotted)
    print(f"{len(scores)} fits | {len(pairs)} paired measurements | "
          f"{len(summary)} summaries | {len(plotted)} bars | max error {error:.3g}")
    return values
