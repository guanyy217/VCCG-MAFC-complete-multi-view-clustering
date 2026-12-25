# metrics.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def _to_1based_contiguous(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L).reshape(-1)
    u = np.unique(L)
    mp = {v: i + 1 for i, v in enumerate(u)}
    return np.vectorize(mp.get)(L).astype(np.int64)


def bestMap(L1: np.ndarray, L2: np.ndarray) -> np.ndarray:
    L1 = _to_1based_contiguous(L1)
    L2 = _to_1based_contiguous(L2)
    if L1.shape != L2.shape:
        raise ValueError("size(L1) must == size(L2)")

    nClass = int(max(L1.max(), L2.max()))
    G = np.zeros((nClass, nClass), dtype=np.int64)
    for i in range(1, nClass + 1):
        for j in range(1, nClass + 1):
            G[i - 1, j - 1] = np.sum((L1 == i) & (L2 == j))

    r, c = linear_sum_assignment(-G)
    mapping = np.zeros(nClass + 1, dtype=np.int64)
    for rr, cc in zip(r, c):
        mapping[cc + 1] = rr + 1

    return mapping[L2]


def MutualInfo(L1: np.ndarray, L2: np.ndarray) -> float:
    eps = np.finfo(float).eps

    L1 = _to_1based_contiguous(L1)
    L2 = _to_1based_contiguous(L2)
    if L1.shape != L2.shape:
        raise ValueError("size(L1) must == size(L2)")

    nClass = int(max(L1.max(), L2.max()))
    G = np.zeros((nClass, nClass), dtype=np.float64)
    for i in range(1, nClass + 1):
        for j in range(1, nClass + 1):
            G[i - 1, j - 1] = np.sum((L1 == i) & (L2 == j)) + eps

    sumG = np.sum(G)
    P1 = np.sum(G, axis=1) / sumG
    P2 = np.sum(G, axis=0) / sumG
    H1 = np.sum(-P1 * np.log2(P1))
    H2 = np.sum(-P2 * np.log2(P2))

    denom = max(H1, H2)
    # ✅ 关键：避免 0/0 -> nan（塌缩到单簇时会出现）
    if denom < 1e-12:
        return 0.0

    P12 = G / sumG
    PPP = P12 / (P1[:, None] * P2[None, :])
    PPP[np.abs(PPP) < 1e-12] = 1.0
    MI = np.sum(P12 * np.log2(PPP))
    return float(np.real(MI / denom))


def purity_score(Y: np.ndarray, predY: np.ndarray) -> float:
    Y = _to_1based_contiguous(Y)
    predY = _to_1based_contiguous(predY)

    predLidx = np.unique(predY)
    correnum = 0
    for pl in predLidx:
        incluster = Y[predY == pl]
        if incluster.size == 0:
            continue
        mx = int(incluster.max())
        hist = np.bincount(incluster, minlength=mx + 1)[1:]
        correnum += int(hist.max()) if hist.size > 0 else 0
    return float(correnum / max(len(predY), 1))


def ClusteringMeasure(Y: np.ndarray, predY: np.ndarray) -> dict:
    Y = np.asarray(Y).reshape(-1)
    predY = np.asarray(predY).reshape(-1)
    if Y.shape != predY.shape:
        raise ValueError("Y and predY must have same length")

    Purity = purity_score(Y, predY)
    res = bestMap(Y, predY)

    Y1 = _to_1based_contiguous(Y)
    ACC = float(np.mean(Y1 == res))
    MIhat = MutualInfo(Y, res)
    ARI = float(adjusted_rand_score(Y1, res))

    return {"ACC": ACC, "NMI": MIhat, "Purity": Purity, "ARI": ARI}


# 兼容旧调用名
def clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return ClusteringMeasure(y_true, y_pred)
