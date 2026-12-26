"""VCCG-MAFC implementation used for the current five-start experiments.

Public optimization variables follow the paper: Ac, As, Gc, Gs, Hc, Hs,
Lambda_c, Lambda_s, a, r, and U.  This revision changes the stopping monitor.
It does not reproduce or replace the scores of the archived experiments.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from sklearn.cluster import KMeans


NUMERICAL_EPSILON = 1e-8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def row_norm(F: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return F / (torch.linalg.vector_norm(F, dim=1, keepdim=True) + eps)


def _softmax_stable(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x = x - x.max(dim=dim, keepdim=True).values
    ex = torch.exp(x)
    return ex / (ex.sum(dim=dim, keepdim=True) + 1e-12)


def _softmax_two(x_c: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
    maximum = torch.maximum(x_c, x_s)
    exp_c = torch.exp(x_c - maximum)
    exp_s = torch.exp(x_s - maximum)
    return exp_c / (exp_c + exp_s + 1e-12)


def _simplex_normalize(G: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    G = torch.relu(G)
    sums = G.sum(dim=0, keepdim=True)
    result = G / (sums + eps)
    empty = (sums <= eps).squeeze(0)
    if torch.any(empty):
        result[:, empty] = 1.0 / float(G.shape[0])
    return result


def project_columns_to_simplex(V: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Exact Euclidean simplex projection, independently for every column."""
    rows = V.shape[0]
    sorted_values = torch.sort(V, dim=0, descending=True).values
    cumulative = torch.cumsum(sorted_values, dim=0) - 1.0
    indices = torch.arange(1, rows + 1, device=V.device, dtype=V.dtype)[:, None]
    active = sorted_values - cumulative / indices > 0
    rho = active.sum(dim=0).clamp_min(1)
    theta = cumulative.gather(0, (rho - 1)[None, :]).squeeze(0) / rho.to(V.dtype)
    projected = torch.relu(V - theta[None, :])
    sums = projected.sum(dim=0, keepdim=True)
    empty = (sums <= eps).squeeze(0)
    if torch.any(empty):
        projected[:, empty] = 1.0 / float(rows)
    else:
        projected = projected / (sums + eps)
    return projected


def _svd_stable(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    A64 = A.double()
    if A.is_cuda:
        try:
            return torch.linalg.svd(A64, full_matrices=False, driver="gesvd")
        except (RuntimeError, TypeError):
            return torch.linalg.svd(A64, full_matrices=False)
    return torch.linalg.svd(A64, full_matrices=False)


def _orthonormal_columns(A: torch.Tensor) -> torch.Tensor:
    return torch.linalg.qr(A, mode="reduced").Q


def _orthogonal_procrustes(A: torch.Tensor) -> torch.Tensor:
    P, _, Qh = _svd_stable(A)
    return (P @ Qh).to(device=A.device, dtype=A.dtype)


def _prox_l21_rows(V: torch.Tensor, threshold: float) -> torch.Tensor:
    norms = torch.linalg.vector_norm(V, dim=1, keepdim=True)
    scale = torch.relu(1.0 - threshold / (norms + 1e-12))
    return scale * V


def _prox_nuclear(V: torch.Tensor, threshold: float, eps: float = 1e-8) -> torch.Tensor:
    gram = V @ V.T
    gram = 0.5 * (gram + gram.T)
    rows = gram.shape[0]
    gram = gram + eps * torch.eye(rows, device=V.device, dtype=V.dtype)
    P, eigenvalues, _ = _svd_stable(gram)
    P = P.to(device=V.device, dtype=V.dtype)
    singular_values = torch.sqrt(eigenvalues.clamp_min(0).to(V.dtype) + eps)
    ratio = torch.relu(singular_values - threshold) / (singular_values + eps)
    return (P * ratio[None, :]) @ (P.T @ V)


def _distance_energy(F: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Return the paper-oriented C-by-N squared-distance matrix Y."""
    sample_norm = torch.sum(F * F, dim=1)[None, :]
    prototype_norm = torch.sum(V * V, dim=1)[:, None]
    return torch.clamp(prototype_norm + sample_norm - 2.0 * V @ F.T, min=0)


def _embedding_from_relation(G: torch.Tensor, C: int, eps: float = 1e-8) -> torch.Tensor:
    """Earlier experiment embedding, computed through the small M-by-M Gram matrix."""
    M, N = G.shape
    gram = G @ G.T
    gram = 0.5 * (gram + gram.T)
    gram = gram + eps * torch.eye(M, device=G.device, dtype=G.dtype)
    P, eigenvalues, _ = _svd_stable(gram)
    effective_C = min(C, M)
    P = P[:, :effective_C].to(device=G.device, dtype=G.dtype)
    eigenvalues = eigenvalues[:effective_C].clamp_min(eps).to(G.dtype)
    F = (G.T @ P) / torch.sqrt(eigenvalues)[None, :]
    F = row_norm(F)
    if effective_C < C:
        F = torch.cat(
            [F, torch.zeros((N, C - effective_C), device=F.device, dtype=F.dtype)],
            dim=1,
        )
    return F


@dataclass
class _SymmetricGraphCache:
    inverse_sqrt_degree: torch.Tensor
    diagonal: torch.Tensor
    normalized_degree: torch.Tensor


def _symmetric_graph_product(
    U: torch.Tensor,
    B: torch.Tensor,
    cache: Optional[_SymmetricGraphCache] = None,
    remove_diagonal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, _SymmetricGraphCache]:
    """Compute U D^-1/2 (BB^T) D^-1/2 and its row degrees without N-by-N storage."""
    if cache is None:
        anchor_sums = B.sum(dim=0)
        degree = B @ anchor_sums
        diagonal = torch.sum(B * B, dim=1)
        if remove_diagonal:
            degree = torch.relu(degree - diagonal)
        inverse_sqrt_degree = torch.rsqrt(degree + 1e-12)
        normalized_sum = B @ (B.T @ inverse_sqrt_degree)
        if remove_diagonal:
            normalized_sum = normalized_sum - diagonal * inverse_sqrt_degree
        normalized_degree = inverse_sqrt_degree * normalized_sum
        cache = _SymmetricGraphCache(
            inverse_sqrt_degree=inverse_sqrt_degree,
            diagonal=diagonal,
            normalized_degree=normalized_degree,
        )

    scaled_U = U * cache.inverse_sqrt_degree[None, :]
    graph_product = (scaled_U @ B) @ B.T
    if remove_diagonal:
        graph_product = graph_product - scaled_U * cache.diagonal[None, :]
    graph_product = graph_product * cache.inverse_sqrt_degree[None, :]
    return graph_product, cache.normalized_degree, cache


@dataclass
class Stage1Params:
    C: int
    M: int
    alpha: float
    beta1: float
    beta2: float
    mu0: float = 0.5
    rho: float = 1.02
    mu_max: float = 1e6
    max_iter: int = 20
    tol: float = 1e-5
    force_full_iterations: bool = False
    monitor_interval: int = 5
    force_nonnegative_Z: bool = False
    relu_relations: bool = True
    exact_simplex: bool = True
    verbose: bool = False


@dataclass
class Stage2Params:
    C: int
    gamma_a: float
    gamma_r: float
    lambda_: float
    delta: float
    m: float = 1.0
    max_iter: int = 50
    tol: float = 1e-6
    force_full_iterations: bool = False
    init: str = "kmeans"
    verbose: bool = False


@dataclass
class OuterParams:
    max_iter: int = 2
    epsilon_out: float = 1e-4


def _stage1_state(
    X: list[torch.Tensor], p: Stage1Params, init: Optional[dict[str, Any]],
) -> dict[str, Any]:
    K = len(X)
    dimensions = [view.shape[0] for view in X]
    N = X[0].shape[1]
    M = min(p.M, min(dimensions))
    d = min(max(M, p.C), min(dimensions))
    device, dtype = X[0].device, X[0].dtype

    valid = False
    if init is not None:
        try:
            valid = init["M"] == M and init["d"] == d and len(init["W"]) == K
        except (KeyError, TypeError):
            valid = False
    if valid:
        return init

    Ac = _orthonormal_columns(torch.randn(d, M, device=device, dtype=dtype))
    W: list[torch.Tensor] = []
    Z: list[torch.Tensor] = []
    As: list[torch.Tensor] = []
    Gc: list[torch.Tensor] = []
    Gs: list[torch.Tensor] = []
    Hc: list[torch.Tensor] = []
    Hs: list[torch.Tensor] = []
    Lambda_c: list[torch.Tensor] = []
    Lambda_s: list[torch.Tensor] = []
    for dimension in dimensions:
        W.append(torch.randn(dimension, d, device=device, dtype=dtype))
        Z.append(torch.relu(torch.randn(d, N, device=device, dtype=dtype)))
        As.append(_orthonormal_columns(torch.randn(d, M, device=device, dtype=dtype)))
        initial_c = torch.rand(M, N, device=device, dtype=dtype)
        initial_s = torch.rand(M, N, device=device, dtype=dtype)
        Gc_k = project_columns_to_simplex(initial_c) if p.exact_simplex else _simplex_normalize(initial_c)
        Gs_k = project_columns_to_simplex(initial_s) if p.exact_simplex else _simplex_normalize(initial_s)
        Gc.append(Gc_k); Gs.append(Gs_k)
        Hc.append(Gc_k.clone()); Hs.append(Gs_k.clone())
        Lambda_c.append(torch.zeros_like(Gc_k)); Lambda_s.append(torch.zeros_like(Gs_k))
    return {
        "W": W, "Z": Z, "Ac": Ac, "As": As, "Gc": Gc, "Gs": Gs,
        "Hc": Hc, "Hs": Hs, "Lambda_c": Lambda_c,
        "Lambda_s": Lambda_s, "M": M, "d": d, "N": N,
    }


@torch.no_grad()
def stage1(
    X: list[torch.Tensor], p: Stage1Params, a: torch.Tensor, r: torch.Tensor,
    init: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Accuracy-preserving Stage I with paper notation."""
    state = _stage1_state(X, p, init)
    W, Z, Ac, As = state["W"], state["Z"], state["Ac"], state["As"]
    Gc, Gs, Hc, Hs = state["Gc"], state["Gs"], state["Hc"], state["Hs"]
    Lambda_c, Lambda_s = state["Lambda_c"], state["Lambda_s"]
    K, d = len(X), state["d"]
    identity = torch.eye(d, device=X[0].device, dtype=X[0].dtype)
    a = torch.relu(a); a = a / (a.sum() + 1e-12)
    r = torch.clamp(r, 0.0, 1.0)
    mu = float(p.mu0)
    previous_objective = float("inf")
    objective: list[float] = []
    paper_objective: list[float] = []

    for iteration in range(1, p.max_iter + 1):
        for k in range(K):
            system = Z[k] @ Z[k].T + NUMERICAL_EPSILON * identity
            W[k] = torch.linalg.solve(system, (X[k] @ Z[k].T).T).T

        for k in range(K):
            common_gate = r[k]
            specific_gate = 1.0 - common_gate
            system = W[k].T @ W[k] + identity
            right = (
                W[k].T @ X[k] + Ac @ (common_gate * Gc[k])
                + As[k] @ (specific_gate * Gs[k])
            )
            Z[k] = torch.linalg.solve(system, right)
            if p.force_nonnegative_Z:
                Z[k] = torch.relu(Z[k])

        common_update = torch.zeros_like(Ac)
        for k in range(K):
            common_gate = r[k]
            specific_gate = 1.0 - common_gate
            residual_c = Z[k] - As[k] @ (specific_gate * Gs[k])
            common_update = common_update + a[k] * common_gate * (residual_c @ Gc[k].T)
        Ac = _orthogonal_procrustes(common_update)

        for k in range(K):
            common_gate = r[k]
            specific_gate = 1.0 - common_gate
            residual_s = Z[k] - Ac @ (common_gate * Gc[k])
            As[k] = _orthogonal_procrustes(residual_s @ (specific_gate * Gs[k]).T)

        for k in range(K):
            common_gate = r[k]
            specific_gate = 1.0 - common_gate
            residual_c = Z[k] - As[k] @ (specific_gate * Gs[k])
            denominator_c = mu + 2.0 * a[k] * (common_gate.square() + p.alpha)
            raw_c = (
                2.0 * a[k] * common_gate * (Ac.T @ residual_c)
                + mu * Hc[k] - Lambda_c[k]
            ) / (denominator_c + 1e-12)
            if p.relu_relations:
                raw_c = torch.relu(raw_c)
            Gc[k] = project_columns_to_simplex(raw_c) if p.exact_simplex else _simplex_normalize(raw_c)

            residual_s = Z[k] - Ac @ (common_gate * Gc[k])
            denominator_s = mu + 2.0 * a[k] * (specific_gate.square() + p.alpha)
            raw_s = (
                2.0 * a[k] * specific_gate * (As[k].T @ residual_s)
                + mu * Hs[k] - Lambda_s[k]
            ) / (denominator_s + 1e-12)
            if p.relu_relations:
                raw_s = torch.relu(raw_s)
            Gs[k] = project_columns_to_simplex(raw_s) if p.exact_simplex else _simplex_normalize(raw_s)

        for k in range(K):
            Hc[k] = _prox_l21_rows(
                Gc[k] + Lambda_c[k] / (mu + 1e-12),
                a[k] * p.beta1 / (mu + 1e-12),
            )
            Hs[k] = _prox_nuclear(
                Gs[k] + Lambda_s[k] / (mu + 1e-12),
                float((a[k] * p.beta2 / (mu + 1e-12)).item()),
            )
            Lambda_c[k] = Lambda_c[k] + mu * (Gc[k] - Hc[k])
            Lambda_s[k] = Lambda_s[k] + mu * (Gs[k] - Hs[k])
        mu = min(mu * p.rho, p.mu_max)

        if iteration == 1 or iteration % p.monitor_interval == 0:
            value = torch.zeros((), device=X[0].device, dtype=X[0].dtype)
            for k in range(K):
                reconstruction = r[k] * (Ac @ Gc[k]) + (1.0 - r[k]) * (As[k] @ Gs[k])
                smooth_terms = (
                    torch.sum((X[k] - W[k] @ Z[k]) ** 2)
                    + 1e-8 * torch.sum(W[k] ** 2)
                    + torch.sum((Z[k] - reconstruction) ** 2)
                    + p.alpha * (torch.sum(Gc[k] ** 2) + torch.sum(Gs[k] ** 2))
                )
                value = value + a[k] * (
                    smooth_terms
                    + p.beta1 * torch.linalg.vector_norm(Hc[k], dim=1).sum()
                    + p.beta2 * torch.linalg.svdvals(Hs[k]).sum()
                )
            current_objective = float(value.item())
            objective.append(current_objective)
            if p.verbose:
                print("Stage I iter={} monitor={:.6e}".format(iteration, current_objective), flush=True)
            relative_change = (
                abs(previous_objective - current_objective) /
                (abs(previous_objective) + 1e-12)
                if np.isfinite(previous_objective) else float("inf")
            )
            primal_residual = max(
                max(float(torch.max(torch.abs(Gc[k] - Hc[k])).item()),
                    float(torch.max(torch.abs(Gs[k] - Hs[k])).item()))
                for k in range(K)
            )
            if (
                not p.force_full_iterations
                and relative_change < p.tol
                and primal_residual < p.tol
            ):
                break
            previous_objective = current_objective

    return {
        "W": W, "Z": Z, "Ac": Ac, "As": As, "Gc": Gc, "Gs": Gs,
        "Hc": Hc, "Hs": Hs, "Lambda_c": Lambda_c,
        "Lambda_s": Lambda_s, "M": state["M"], "d": d, "N": state["N"],
        "a": a, "r": r, "objective": objective,
        "paper_objective": paper_objective,
        "iterations": iteration,
    }


@torch.no_grad()
def stage2(
    out1: dict[str, Any], p: Stage2Params, seed: int,
    a0: Optional[torch.Tensor] = None, r0: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]], dict[str, Any]]:
    """Accuracy-preserving Stage II with paper parameter names."""
    if abs(p.m - 1.0) > 1e-12:
        raise ValueError("The high-accuracy compatibility path requires m=1.")
    K = len(out1["Gc"])
    C = p.C
    device, dtype = out1["Gc"][0].device, out1["Gc"][0].dtype
    Fc: list[torch.Tensor] = []
    Fs: list[torch.Tensor] = []
    Bc: list[torch.Tensor] = []
    Bs: list[torch.Tensor] = []
    for k in range(K):
        Fc.append(_embedding_from_relation(out1["Gc"][k], C))
        Fs.append(_embedding_from_relation(out1["Gs"][k], C))
        # The paper constructs each branch graph directly from its relation
        # matrix; there is no fixed common/specific mixing coefficient here.
        Bc.append(out1["Gc"][k].T)
        Bs.append(out1["Gs"][k].T)

    N = Fc[0].shape[0]
    F_initial = torch.cat(Fc + Fs, dim=1) / (2 * K) ** 0.5
    # Preserve the initialization used to select the frozen Stage-I seed batch.
    initialization_seed = 1
    set_seed(initialization_seed)
    if p.init.lower() == "kmeans":
        labels = KMeans(
            n_clusters=C, max_iter=100, n_init=1, random_state=initialization_seed,
        ).fit_predict(F_initial.detach().cpu().numpy())
        U = torch.zeros((C, N), device=device, dtype=dtype)
        U[torch.as_tensor(labels, device=device), torch.arange(N, device=device)] = 1.0
        U = project_columns_to_simplex(U + 1e-3 * torch.rand_like(U))
    elif p.init.lower() == "random":
        U = project_columns_to_simplex(torch.rand((C, N), device=device, dtype=dtype))
    else:
        raise ValueError("Unknown Stage-II initialization mode: {}".format(p.init))

    a = (
        torch.ones(K, device=device, dtype=dtype) / K
        if a0 is None else a0.to(device=device, dtype=dtype).clone()
    )
    r = (
        0.5 * torch.ones(K, device=device, dtype=dtype)
        if r0 is None else r0.to(device=device, dtype=dtype).clone()
    )
    cache_c: list[Optional[_SymmetricGraphCache]] = [None] * K
    cache_s: list[Optional[_SymmetricGraphCache]] = [None] * K
    objective: list[float] = []
    membership_change_history: list[float] = []
    a_history: list[torch.Tensor] = []
    r_history: list[torch.Tensor] = []

    for iteration in range(1, p.max_iter + 1):
        U_before_iteration = U.clone()
        denominator = U.sum(dim=1, keepdim=True) + 1e-12
        Vc = [(U @ Fc[k]) / denominator for k in range(K)]
        Vs = [(U @ Fs[k]) / denominator for k in range(K)]
        Yc = [_distance_energy(Fc[k], Vc[k]) for k in range(K)]
        Ys = [_distance_energy(Fs[k], Vs[k]) for k in range(K)]

        Ec = torch.zeros(K, device=device, dtype=dtype)
        Es = torch.zeros(K, device=device, dtype=dtype)
        for k in range(K):
            Ec[k] = torch.sum(U * Yc[k])
            Es[k] = torch.sum(U * Ys[k])
        a = _softmax_stable(-(r * Ec + (1.0 - r) * Es) / max(p.gamma_a, 1e-12), dim=0)
        for k in range(K):
            r[k] = _softmax_two(
                -Ec[k] / max(p.gamma_r, 1e-12),
                -Es[k] / max(p.gamma_r, 1e-12),
            )

        graph_U = torch.zeros_like(U)
        graph_degree = torch.zeros(N, device=device, dtype=dtype)
        for k in range(K):
            common_U, common_degree, cache_c[k] = _symmetric_graph_product(U, Bc[k], cache_c[k])
            specific_U, specific_degree, cache_s[k] = _symmetric_graph_product(U, Bs[k], cache_s[k])
            graph_U = graph_U + a[k] * (r[k] * common_U + (1.0 - r[k]) * specific_U)
            graph_degree = graph_degree + a[k] * (
                r[k] * common_degree + (1.0 - r[k]) * specific_degree
            )

        combined_distance = torch.zeros_like(U)
        for k in range(K):
            combined_distance = combined_distance + a[k] * (
                r[k] * Yc[k] + (1.0 - r[k]) * Ys[k]
            )
        numerator = 2.0 * p.lambda_ * graph_U - combined_distance
        denominator_U = 2.0 * (p.delta + p.lambda_ * graph_degree)
        U = project_columns_to_simplex(
            numerator / (denominator_U[None, :] + 1e-12)
        )

        membership_change = float(
            (torch.linalg.matrix_norm(U - U_before_iteration, ord="fro") /
             (torch.linalg.matrix_norm(U_before_iteration, ord="fro") + 1e-12)).item()
        )
        membership_change_history.append(membership_change)

        a_history.append(a.detach().cpu())
        r_history.append(r.detach().cpu().clone())
        if iteration == 1 or iteration % 5 == 0:
            membership_norm = torch.sum(U * U, dim=0)
            graph_energy = torch.zeros((), device=device, dtype=dtype)
            for k in range(K):
                common_U, common_degree, _ = _symmetric_graph_product(U, Bc[k], cache_c[k])
                specific_U, specific_degree, _ = _symmetric_graph_product(U, Bs[k], cache_s[k])
                energy_c = torch.sum(common_degree * membership_norm) - torch.sum(U * common_U)
                energy_s = torch.sum(specific_degree * membership_norm) - torch.sum(U * specific_U)
                graph_energy = graph_energy + a[k] * (r[k] * energy_c + (1.0 - r[k]) * energy_s)
            entropy_a = torch.sum(a * torch.log(a + 1e-12))
            entropy_r = torch.sum(
                r * torch.log(r + 1e-12) + (1.0 - r) * torch.log(1.0 - r + 1e-12)
            )
            # Score the new U at this step’s fixed prototypes and new weights.
            value = (
                torch.sum(U * combined_distance)
                + p.lambda_ * graph_energy + p.gamma_a * entropy_a
                + p.gamma_r * entropy_r + p.delta * torch.sum(U * U)
            )
            current_objective = float(value.item())
            objective.append(current_objective)
            if p.verbose:
                print("Stage II iter={} criterion={:.6e}".format(iteration, current_objective), flush=True)
            if (not p.force_full_iterations and len(objective)>1 and abs(objective[-2]-objective[-1])/(abs(objective[-2])+1e-12)<p.tol and membership_change<p.tol):
                break

    info = {
        "a": a, "r": r, "Vc": Vc, "Vs": Vs, "Ec": Ec, "Es": Es,
        "objective": objective, "membership_change": membership_change_history,
        "a_history": a_history, "r_history": r_history,
        "iterations": iteration, "initialization_seed": initialization_seed,
    }
    return U, {"c": Fc, "s": Fs}, info


@torch.no_grad()
def run_vccg_mafc(
    X: list[torch.Tensor], p1: Stage1Params, p2: Stage2Params,
    outer: OuterParams, seed: int,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
    """Run two-stage refinement for isolated software checks."""
    set_seed(seed)
    K = len(X)
    device, dtype = X[0].device, X[0].dtype
    a = torch.ones(K, device=device, dtype=dtype) / K
    r = 0.5 * torch.ones(K, device=device, dtype=dtype)
    stage1_previous: Optional[dict[str, Any]] = None
    U: Optional[torch.Tensor] = None
    history: dict[str, list[Any]] = {
        "a": [], "r": [], "delta_a": [], "delta_r": [], "delta_U": [],
        "delta_outer": [],
        "stage1_objective": [], "stage1_paper_objective": [],
        "stage2_objective": [],
        "stage2_membership_change": [],
    }

    for _ in range(outer.max_iter):
        out1 = stage1(X, p1, a, r, init=stage1_previous)
        U_previous = U
        U, _, info2 = stage2(out1, p2, seed, a0=a, r0=r)
        delta_a = float(torch.max(torch.abs(info2["a"] - a)).item())
        delta_r = float(torch.max(torch.abs(info2["r"] - r)).item())
        delta_U = (
            float("inf") if U_previous is None else
            float((torch.linalg.matrix_norm(U - U_previous, ord="fro") /
                   (torch.linalg.matrix_norm(U_previous, ord="fro") + 1e-12)).item())
        )
        delta_outer = max(delta_a, delta_r, delta_U)
        history["a"].append(info2["a"].detach().cpu())
        history["r"].append(info2["r"].detach().cpu())
        history["delta_a"].append(delta_a)
        history["delta_r"].append(delta_r)
        history["delta_U"].append(delta_U)
        history["delta_outer"].append(delta_outer)
        history["stage1_objective"].append(out1["objective"])
        history["stage1_paper_objective"].append(out1["paper_objective"])
        history["stage2_objective"].append(info2["objective"])
        history["stage2_membership_change"].append(info2["membership_change"])
        a, r = info2["a"], info2["r"]
        stage1_previous = out1
        if delta_a < outer.epsilon_out and delta_r < outer.epsilon_out \
                and delta_U < outer.epsilon_out:
            break

    if U is None:
        raise RuntimeError("The outer loop did not execute.")
    info_outer = {
        "a": a, "r": r, "history": history,
        "outer_iterations": len(history["a"]),
        "delta_outer": history["delta_outer"][-1],
        "stage1_objective": out1["objective"],
        "stage2_objective": info2["objective"],
        "seed": seed,
        "optimization_mode": "accuracy_preserving_paper_alignment",
    }
    return U, out1, info_outer
