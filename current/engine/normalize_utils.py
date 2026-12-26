"""Data normalization used by the VCCG-MAFC runtime."""

from __future__ import annotations

import numpy as np
import torch
from typing import Union


def _zscore_features(X: np.ndarray, eps: float) -> np.ndarray:
    mean = X.mean(axis=0, keepdims=True)
    std = np.maximum(X.std(axis=0, ddof=0, keepdims=True), 1e-6)
    return (X - mean) / (std + eps)


def _normalize_samples(X: np.ndarray, eps: float) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=0, keepdims=True) + eps)


def normalize_multiview_torch(
    X_views: list[np.ndarray],
    mode: str,
    device: Union[torch.device, str],
    dtype: torch.dtype = torch.float32,
    eps: float = 1e-12,
) -> list[torch.Tensor]:
    """Return each view as the paper's D_k-by-N tensor X_k."""
    mode = mode.lower()
    normalized: list[torch.Tensor] = []
    for X in X_views:
        samples = np.asarray(X, dtype=np.float32)
        if mode == "zscore_feat_l2":
            samples = _zscore_features(samples, eps)
            X_k = _normalize_samples(samples.T, eps)
        elif mode == "zscore_feat":
            X_k = _zscore_features(samples, eps).T
        elif mode == "l2_sample":
            X_k = _normalize_samples(samples.T, eps)
        elif mode == "none":
            X_k = samples.T
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")

        mean_column_norm = max(float(np.linalg.norm(X_k, axis=0).mean()), eps)
        X_k = X_k / mean_column_norm
        normalized.append(torch.as_tensor(X_k, device=device, dtype=dtype))
    return normalized
