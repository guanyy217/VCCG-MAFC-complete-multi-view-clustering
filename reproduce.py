"""Refit VCCG-MAFC on both frozen Image Segmentation views and verify the ICME table."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch

from algo import OuterParams, Stage1Params, Stage2Params, run_vccg_mafc
from metrics import clustering_metrics
from normalize_utils import normalize_multiview_torch


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
METRICS = ("ACC", "NMI", "ARI", "Purity")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Checksum differs for {path.name}")


def check_scores(path, truth, specimen):
    row = json.loads(path.read_text(encoding="utf8"))
    pred = path.with_name(path.stem + "_prediction.npy")
    verify(pred, row["prediction_sha256"])
    if row["manifest_sha256"] != sha(DATA / "manifest.json") or row["seed"] != specimen["seed"]:
        raise ValueError(f"Run provenance differs for {path.stem}")
    scores = clustering_metrics(truth, np.load(pred, allow_pickle=False))
    error = {m: float(scores[m]) - specimen["scores"][m] for m in METRICS}
    if max(abs(v) for v in error.values()) > 1e-10:
        raise ValueError(f"Run {specimen['run']} failed verification. Measured {scores}, differences {error}")
    return dict(run=specimen["run"], seed=specimen["seed"], **scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, choices=range(1, 11), nargs="+",
                        help="Run selected historical starts instead of all ten")
    parser.add_argument("--out", type=Path, default=Path("runs/image-segmentation"))
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    verify(ROOT / "algo.py", manifest["core_sha256"])
    verify(ROOT / "normalize_utils.py", manifest["normalization_sha256"])
    verify(ROOT / "metrics.py", manifest["metric_sha256"])
    verify(DATA / "features.npz", manifest["features_sha256"])
    if not torch.cuda.is_available():
        raise RuntimeError("This exact reproduction uses CUDA and a CUDA-enabled PyTorch installation.")
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "features.npz", allow_pickle=False) as archive:
        views = [archive[f"X{i}"] for i in range(2)]
    if [x.shape for x in views] != [(2310, 9), (2310, 10)]:
        raise ValueError("Unexpected input shapes")
    X = normalize_multiview_torch(views, mode="zscore_feat_l2", device=device, dtype=torch.float32)
    p1 = Stage1Params(C=7, M=14, alpha=1.0, beta1=0.0, beta2=10.0, max_iter=20)
    p2 = Stage2Params(C=7, gamma_a=1000.0, gamma_r=1000.0, lambda_=0.1, delta=1e-6, m=1, max_iter=50)
    outer = OuterParams(max_iter=2)
    cases = manifest["paper_runs"]
    if [c["run"] for c in cases] != list(range(1, 11)) or len({c["seed"] for c in cases}) != 10:
        raise ValueError("Expected the ten unique paper starts in chronological order")
    selected = set(args.runs or range(1, 11))
    for case in cases:
        i, seed = case["run"], case["seed"]
        if i not in selected:
            continue
        meta = args.out / f"run_{i:02d}.json"
        pred_file = args.out / f"run_{i:02d}_prediction.npy"
        if meta.exists() or pred_file.exists():
            raise FileExistsError(f"Run {i} already has output. Choose a fresh --out or different --runs.")
        if seed == 42:
            raise ValueError("Forbidden initialization seed")
        start = perf_counter()
        U, graphs, info = run_vccg_mafc(X, p1, p2, outer, seed)
        membership = U.detach().cpu().numpy()
        if membership.shape != (7, 2310) or not np.isfinite(membership).all() or membership.min() < -1e-6:
            raise ValueError(f"Invalid membership in run {i}")
        if np.max(np.abs(membership.sum(0)-1)) > 1e-4 or graphs["M"] != 9 or info["outer_iterations"] != 2:
            raise ValueError(f"Anchor budget, optimization or membership drift in run {i}")
        pred = np.argmax(membership, axis=0).astype(np.int64)
        if np.unique(pred).size != 7:
            raise ValueError(f"Run {i} did not yield seven occupied clusters")
        np.save(pred_file, pred, allow_pickle=False)
        meta.write_text(json.dumps(dict(
            run=i, seed=seed, prediction_sha256=sha(pred_file),
            manifest_sha256=sha(DATA / "manifest.json"), torch=torch.__version__,
            gpu=torch.cuda.get_device_name(device), seconds=perf_counter()-start,
        ), indent=2) + "\n", encoding="utf8")
        print(f"Fitted run {i} and froze predictions", flush=True)

    # Class labels are read only after the requested fits have completed.
    verify(DATA / "labels.npy", manifest["labels_sha256"])
    truth = np.load(DATA / "labels.npy", allow_pickle=False)
    rows = []
    for case in cases:
        meta = args.out / f"run_{case['run']:02d}.json"
        if meta.exists():
            row = check_scores(meta, truth, case)
            rows.append(row)
            print("PASS", row, flush=True)
    with (args.out / "folds.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", "seed", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) == 10:
        report = {m: dict(mean_pct=100*statistics.mean(r[m] for r in rows),
                          sample_sd_pct=100*statistics.stdev(r[m] for r in rows))
                  for m in METRICS}
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print("PASS. All ten paper runs and 40 metrics verified.", report, flush=True)


if __name__ == "__main__":
    main()
