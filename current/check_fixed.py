"""Reproduce fixed-weight J versus L for Image Segmentation. Report all eight datasets separately."""
import argparse
import csv
import hashlib
from pathlib import Path

from replay import (
    HERE, algo, variants, read, sha, require, truth, views, write, pin,
    adjusted_rand_score, normalized_mutual_info_score, linear_sum_assignment,
    np, torch, threadpool_limits,
)
import lc_solver

XFILE = HERE.parent / "data" / "features.npz"
YFILE = XFILE.with_name("labels.npy")
REFERENCE = HERE / "reference" / "fixed_weights.csv"
METHODS = ("JF1", "JF2", "LF1", "LF2")
METRICS = ("ACC", "NMI", "ARI")
SEEDS = (1, 2, 3, 4, 5)
DATASETS = ("ORL", "Flower17", "UCI", "Image segmentation", "scene", "MNIST-10k", "ALOI", "AWA")


def contract():
    plan = read(HERE / "study.json")
    spec = plan["data"][0]
    require(spec["name"] == "Image segmentation" and sha(XFILE) == spec["file"], "Check the feature archive")
    order = np.random.default_rng(0).permutation(spec["n"])
    require(hashlib.sha256(order.tobytes()).hexdigest() == spec["order"], "Check the sample order")
    code = [Path(__file__), HERE / "replay.py", HERE / "lc_solver.py", *(HERE / "engine").glob("*.py")]
    meta = dict(code={f.name: sha(f) for f in code}, features=spec["file"], order=spec["order"],
                plan=sha(HERE / "study.json"), setting=7, starts=list(SEEDS), pilot=0)
    return spec, order, plan["grid"][meta["setting"]], meta


@torch.no_grad()
def paired(X, C, cfg, seed):
    first = algo.Stage1Params(C=C, M=2*C, alpha=cfg["alpha"], beta1=cfg["beta1"],
                              beta2=cfg["beta2"], relu_relations=False, exact_simplex=True)
    second = algo.Stage2Params(C=C, gamma_a=cfg["gamma"], gamma_r=cfg["gamma"],
                               lambda_=0.001, delta=1e-5)
    K = len(X)
    algo.set_seed(seed)
    start = algo._stage1_state(X, first, None)
    for name in ("Gc", "Hc", "Lambda_c"):
        start[name] = [start[name][0].clone() for _ in X]
    predictions = {}
    for method, solver in (("J", algo.stage1), ("L", lc_solver.stage1)):
        algo.set_seed(seed)
        state = algo._stage1_state(X, first, None)
        for name in ("Gc", "Hc", "Lambda_c"):
            state[name] = [state[name][0].clone() for _ in X]
        for name in ("W", "Z", "Ac", "As", "Gc", "Gs", "Hc", "Hs", "Lambda_c", "Lambda_s"):
            a0, b0 = start[name], state[name]
            if isinstance(a0, list):
                require(len(a0) == len(b0) and all(torch.equal(a, b) for a, b in zip(a0, b0)), name)
            else:
                require(torch.equal(a0, b0), name)
        a = torch.ones(K, dtype=X[0].dtype) / K
        r = torch.full_like(a, 0.5)
        for step in (1, 2):
            state = solver(X, first, a, r, init=state)
            if method == "L":
                require(all(torch.equal(x, state["Gc"][0]) for x in state["Gc"]), "L has untied links")
            for name in ("Gc", "Hc", "Lambda_c"):
                require(len({x.data_ptr() for x in state[name]}) == K, "A per-view copy was lost")
            U, _, meta = variants.stage2_controlled_reliability(
                state, second, seed, a, r, use_specific_branch=True, update_a=False, update_r=False
            )
            a, r = meta["a"], meta["r"]
            require(torch.all(a == 1/K) and torch.all(r == 0.5), "Weights changed")
            for x in (U, *state["Gc"], *state["Gs"]):
                require(torch.isfinite(x).all() and x.min() >= 0 and (x.sum(0)-1).abs().max() < 1e-8,
                        "Invalid membership or graph")
            predictions[f"{method}F{step}"] = U.argmax(0).numpy().astype(np.int16)
    return predictions


def fit(out):
    spec, order, cfg, meta = contract()
    out.mkdir(exist_ok=False, parents=True)
    X = views(XFILE, spec, order)
    files = {}
    for seed in (0, *SEEDS):
        result = paired(X, spec["C"], cfg, seed)
        require(set(result) == set(METHODS), "Incomplete pair")
        for key, values in result.items():
            path = out / f"{key}_{seed}.npy"
            with path.open("xb") as stream:
                np.save(stream, values, allow_pickle=False)
            files[path.name] = sha(path)
        print("Start", seed, "occupied", [int(np.unique(result[key]).size) for key in METHODS], flush=True)
    pin(out / "predictions.json", dict(protocol=meta, files=files))
    print("All predictions saved. Start 0 is excluded from scores.")


def reference():
    records = {}
    with REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], int(row["seed"]), row["key"]
            require(key not in records, "Duplicate reference condition")
            values = np.array([float(row[m]) for m in METRICS])
            require(np.isfinite(values).all() and (values[:2] >= 0).all() and abs(values).max() <= 100.000001,
                    "Invalid reference values")
            records[key] = values
    expected = {(d, s, a + w + j) for d in DATASETS for s in SEEDS for a in "JL" for w in "FA" for j in "12"}
    require(set(records) == expected, "Incomplete or unknown reference rows")
    return records


def score(out):
    spec, order, _, meta = contract()
    doc = read(out / "predictions.json")
    require(meta == doc["protocol"], "Code or features changed")
    expected = {f"{key}_{s}.npy" for s in (0, *SEEDS) for key in METHODS}
    require(set(doc["files"]) == expected, "Incomplete prediction list")
    for name in sorted(expected):
        require(sha(out / name) == doc["files"][name], "Prediction changed: " + name)
    with (HERE / "reference" / "links.csv").open(encoding="utf-8-sig", newline="") as f:
        hashes = {(row["key"], int(row["seed"])): row["sha"] for row in csv.DictReader(f)}
    for s in SEEDS:
        for key in ("JF1", "JF2"):
            require(doc["files"][f"{key}_{s}.npy"] == hashes[key, s], "Original JF predictions differ")
    require(sha(YFILE) == "58556ee022d90cfbefb58876b00b20f04aba0a6d3ff16c49bfced2e93d3a95a9", "Labels changed")
    y = truth(XFILE, order)
    _, classes = np.unique(y, return_inverse=True)
    target = reference()
    rows = []
    for key in METHODS:
        scores = []
        for seed in SEEDS:
            z = np.load(out / f"{key}_{seed}.npy", allow_pickle=False)
            require(z.shape == y.shape and z.dtype == np.int16 and 0 <= z.min() and z.max() < spec["C"],
                    "Invalid prediction array")
            tab = np.zeros((spec["C"], spec["C"]), dtype=np.int64)
            np.add.at(tab, (classes, z), 1)
            acc = tab[linear_sum_assignment(tab, maximize=True)].sum() / len(y)
            values = 100*np.array([acc, normalized_mutual_info_score(y, z, average_method="max"),
                                   adjusted_rand_score(y, z)])
            np.testing.assert_allclose(values, target[spec["name"], seed, key], atol=1e-8, rtol=0)
            scores.append(values)
            rows.append(dict(key=key, seed=seed, **dict(zip(METRICS, values))))
        print(key, " ".join(f"{m} {v:.4f}" for m, v in zip(METRICS, np.mean(scores, axis=0))))
    write(out / "scores.csv", rows)
    print("Verified 60 values from 20 readouts. JF matches the original run.")


def summary():
    records = reference()
    for step in "12":
        print("Pass", step, "J minus L in percentage points. Five starts per dataset.")
        for weight in "FA":
            gaps = np.array([np.mean([records[d, s, "J" + weight + step] - records[d, s, "L" + weight + step]
                                      for s in SEEDS], axis=0) for d in DATASETS])
            print("Fixed" if weight == "F" else "Adaptive", *METRICS)
            for d, row in zip(DATASETS, gaps):
                print(d, *(f"{x:+.4f}" for x in row))
            for tag, values in (("Mean", gaps.mean(0)), ("Median", np.median(gaps, axis=0)),
                                ("Without MNIST-10k", gaps[np.array(DATASETS) != "MNIST-10k"].mean(0))):
                print(tag, *(f"{x:+.4f}" for x in values))
            print("Datasets favoring J", *(gaps > 1e-9).sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "summary"))
    parser.add_argument("--out", type=Path, default=Path("fixed-demo"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        if args.action == "summary":
            summary()
        elif args.action == "fit":
            fit(args.out.resolve())
        else:
            score(args.out.resolve())
