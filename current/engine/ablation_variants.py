"""Paper-defined ablations isolated from the locked high-accuracy core.

The default/full path delegates directly to :func:`algo.run_vccg_mafc`.  This
module exists so that ablation-only controls never alter ``algo.py`` or its
reported full-model outputs.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import torch
from sklearn.cluster import KMeans

from algo import (
    NUMERICAL_EPSILON,
    OuterParams,
    Stage1Params,
    Stage2Params,
    _distance_energy,
    _embedding_from_relation,
    _orthogonal_procrustes,
    _prox_l21_rows,
    _prox_nuclear,
    _softmax_stable,
    _softmax_two,
    _stage1_state,
    _symmetric_graph_product,
    project_columns_to_simplex,
    row_norm,
    run_vccg_mafc,
    set_seed,
    stage1,
    stage2,
)


PAPER_ABLATIONS: dict[str, str] = {
    "Full": "Locked full model.",
    "Ours-a": (
        "Replace the view-conditioned common relations G_k^c by one unified "
        "common relation G^c; retain the common basis, specific branches, "
        "adaptive reliability, and the two-pass feedback correction."
    ),
    "Ours-b": (
        "Remove the view-specific relation branch and fix r_k=1; retain "
        "adaptive view contribution weights and two passes."
    ),
    "Ours-c": (
        "Fix a_k=1/K and r_k=1/2 throughout; retain both relation branches "
        "and the same two-pass computation budget."
    ),
    "Ours-d": (
        "Execute one Stage-I/Stage-II pass, so Stage-II reliability is not "
        "fed back to Stage I."
    ),
}


@torch.no_grad()
def stage1_unified_common_relation(
    X: list[torch.Tensor],
    p: Stage1Params,
    a: torch.Tensor,
    r: torch.Tensor,
    init: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Stage I for Ours-a with a single common sample--anchor relation."""
    state = _stage1_state(X, p, init)
    W, Z, Ac, As = state["W"], state["Z"], state["Ac"], state["As"]
    Gs, Hs = state["Gs"], state["Hs"]
    Lambda_s = state["Lambda_s"]
    K, d = len(X), state["d"]
    identity = torch.eye(d, device=X[0].device, dtype=X[0].dtype)
    a = torch.relu(a)
    a = a / (a.sum() + 1e-12)
    r = torch.clamp(r, 0.0, 1.0)

    # The first common relation consumes the same frozen initialization stream
    # as the full model.  The remaining view-specific initial common relations
    # are deliberately discarded because Ours-a has only one such variable.
    Gc = state["Gc"][0]
    Hc = state["Hc"][0]
    Lambda_c = state["Lambda_c"][0]
    mu = float(p.mu0)
    previous_monitor = float("inf")
    monitor: list[float] = []

    for iteration in range(1, p.max_iter + 1):
        for k in range(K):
            system = Z[k] @ Z[k].T + 1e-8 * identity
            W[k] = torch.linalg.solve(system, (X[k] @ Z[k].T).T).T

        for k in range(K):
            system = W[k].T @ W[k] + identity
            right = (
                W[k].T @ X[k]
                + Ac @ (r[k] * Gc)
                + As[k] @ ((1.0 - r[k]) * Gs[k])
            )
            Z[k] = torch.linalg.solve(system, right)
            if p.force_nonnegative_Z:
                Z[k] = torch.relu(Z[k])

        common_update = torch.zeros_like(Ac)
        for k in range(K):
            residual_c = Z[k] - As[k] @ ((1.0 - r[k]) * Gs[k])
            common_update = common_update + a[k] * r[k] * (residual_c @ Gc.T)
        Ac = _orthogonal_procrustes(common_update)

        for k in range(K):
            residual_s = Z[k] - Ac @ (r[k] * Gc)
            As[k] = _orthogonal_procrustes(
                residual_s @ ((1.0 - r[k]) * Gs[k]).T
            )

        common_numerator = mu * Hc - Lambda_c
        common_denominator = torch.as_tensor(
            mu, device=X[0].device, dtype=X[0].dtype
        )
        for k in range(K):
            residual_c = Z[k] - As[k] @ ((1.0 - r[k]) * Gs[k])
            common_numerator = (
                common_numerator
                + 2.0 * a[k] * r[k] * (Ac.T @ residual_c)
            )
            common_denominator = common_denominator + 2.0 * a[k] * (
                r[k].square() + p.alpha
            )
        raw_c = common_numerator / (common_denominator + 1e-12)
        if p.relu_relations:
            raw_c = torch.relu(raw_c)
        Gc = (
            project_columns_to_simplex(raw_c)
            if p.exact_simplex
            else torch.relu(raw_c) / (torch.relu(raw_c).sum(dim=0, keepdim=True) + 1e-12)
        )

        for k in range(K):
            specific_gate = 1.0 - r[k]
            residual_s = Z[k] - Ac @ (r[k] * Gc)
            denominator_s = mu + 2.0 * a[k] * (
                specific_gate.square() + p.alpha
            )
            raw_s = (
                2.0 * a[k] * specific_gate * (As[k].T @ residual_s)
                + mu * Hs[k] - Lambda_s[k]
            ) / (denominator_s + 1e-12)
            if p.relu_relations:
                raw_s = torch.relu(raw_s)
            Gs[k] = (
                project_columns_to_simplex(raw_s)
                if p.exact_simplex
                else torch.relu(raw_s) / (torch.relu(raw_s).sum(dim=0, keepdim=True) + 1e-12)
            )

        # sum_k a_k = 1, so the unified common l2,1 coefficient is beta1.
        Hc = _prox_l21_rows(
            Gc + Lambda_c / (mu + 1e-12),
            p.beta1 / (mu + 1e-12),
        )
        Lambda_c = Lambda_c + mu * (Gc - Hc)
        for k in range(K):
            Hs[k] = _prox_nuclear(
                Gs[k] + Lambda_s[k] / (mu + 1e-12),
                float((a[k] * p.beta2 / (mu + 1e-12)).item()),
            )
            Lambda_s[k] = Lambda_s[k] + mu * (Gs[k] - Hs[k])
        mu = min(mu * p.rho, p.mu_max)

        if iteration == 1 or iteration % p.monitor_interval == 0:
            value = torch.zeros((), device=X[0].device, dtype=X[0].dtype)
            common_regularizer = p.beta1 * torch.linalg.vector_norm(Hc, dim=1).sum()
            for k in range(K):
                reconstruction = r[k] * (Ac @ Gc) + (1.0 - r[k]) * (As[k] @ Gs[k])
                value = value + a[k] * (
                    torch.sum((X[k] - W[k] @ Z[k]) ** 2)
                    + 1e-8 * torch.sum(W[k] ** 2)
                    + torch.sum((Z[k] - reconstruction) ** 2)
                    + p.alpha * (torch.sum(Gc ** 2) + torch.sum(Gs[k] ** 2))
                    + common_regularizer
                    + p.beta2 * torch.linalg.svdvals(Hs[k]).sum()
                )
            current_monitor = float(value.item())
            monitor.append(current_monitor)
            relative_change = (
                abs(previous_monitor - current_monitor)
                / (abs(previous_monitor) + 1e-12)
                if np.isfinite(previous_monitor)
                else float("inf")
            )
            primal_residual = max(
                float(torch.max(torch.abs(Gc - Hc)).item()),
                max(
                    float(torch.max(torch.abs(Gs[k] - Hs[k])).item())
                    for k in range(K)
                ),
            )
            if not p.force_full_iterations and relative_change < p.tol and primal_residual < p.tol:
                break
            previous_monitor = current_monitor

    return {
        "W": W,
        "Z": Z,
        "Ac": Ac,
        "As": As,
        "Gc": [Gc] * K,
        "Gs": Gs,
        "Hc": [Hc] * K,
        "Hs": Hs,
        "Lambda_c": [Lambda_c] * K,
        "Lambda_s": Lambda_s,
        "M": state["M"],
        "d": d,
        "N": state["N"],
        "a": a,
        "r": r,
        "objective": monitor,
        "iterations": iteration,
    }


@torch.no_grad()
def stage2_controlled_reliability(
    out1: dict[str, Any],
    p: Stage2Params,
    seed: int,
    a0: torch.Tensor,
    r0: torch.Tensor,
    *,
    use_specific_branch: bool,
    update_a: bool,
    update_r: bool,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]], dict[str, Any]]:
    """Stage II used only for Ours-b/Ours-c reliability controls."""
    if abs(p.m - 1.0) > 1e-12:
        raise ValueError("The locked high-accuracy path requires m=1.")
    K = len(out1["Gc"])
    C = p.C
    device, dtype = out1["Gc"][0].device, out1["Gc"][0].dtype
    Fc = [_embedding_from_relation(out1["Gc"][k], C) for k in range(K)]
    Fs = [_embedding_from_relation(out1["Gs"][k], C) for k in range(K)]
    Bc = [out1["Gc"][k].T for k in range(K)]
    Bs = [out1["Gs"][k].T for k in range(K)]

    N = Fc[0].shape[0]
    if use_specific_branch:
        F_initial = torch.cat(Fc + Fs, dim=1) / (2 * K) ** 0.5
    else:
        F_initial = torch.cat(Fc, dim=1) / K ** 0.5
    initialization_seed = 1
    set_seed(initialization_seed)
    labels = KMeans(
        n_clusters=C, max_iter=100, n_init=1, random_state=initialization_seed
    ).fit_predict(F_initial.detach().cpu().numpy())
    U = torch.zeros((C, N), device=device, dtype=dtype)
    U[torch.as_tensor(labels, device=device), torch.arange(N, device=device)] = 1.0
    U = project_columns_to_simplex(U + 1e-3 * torch.rand_like(U))

    a = a0.to(device=device, dtype=dtype).clone()
    r = r0.to(device=device, dtype=dtype).clone()
    cache_c = [None] * K
    cache_s = [None] * K
    previous_monitor = float("inf")
    monitor: list[float] = []
    a_history: list[torch.Tensor] = []
    r_history: list[torch.Tensor] = []

    for iteration in range(1, p.max_iter + 1):
        U_before_iteration = U.clone()
        cluster_mass = U.sum(dim=1, keepdim=True) + 1e-12
        Vc = [(U @ Fc[k]) / cluster_mass for k in range(K)]
        Yc = [_distance_energy(Fc[k], Vc[k]) for k in range(K)]
        Ec = torch.stack([torch.sum(U * Yc[k]) for k in range(K)])
        if use_specific_branch:
            Vs = [(U @ Fs[k]) / cluster_mass for k in range(K)]
            Ys = [_distance_energy(Fs[k], Vs[k]) for k in range(K)]
            Es = torch.stack([torch.sum(U * Ys[k]) for k in range(K)])
        else:
            Vs, Ys = [], []
            Es = torch.zeros_like(Ec)

        if update_a:
            evidence = r * Ec + (1.0 - r) * Es
            a = _softmax_stable(-evidence / max(p.gamma_a, 1e-12), dim=0)
        if update_r:
            for k in range(K):
                r[k] = _softmax_two(
                    -Ec[k] / max(p.gamma_r, 1e-12),
                    -Es[k] / max(p.gamma_r, 1e-12),
                )

        graph_U = torch.zeros_like(U)
        graph_degree = torch.zeros(N, device=device, dtype=dtype)
        for k in range(K):
            common_U, common_degree, cache_c[k] = _symmetric_graph_product(
                U, Bc[k], cache_c[k]
            )
            graph_U = graph_U + a[k] * r[k] * common_U
            graph_degree = graph_degree + a[k] * r[k] * common_degree
            if use_specific_branch:
                specific_U, specific_degree, cache_s[k] = _symmetric_graph_product(
                    U, Bs[k], cache_s[k]
                )
                graph_U = graph_U + a[k] * (1.0 - r[k]) * specific_U
                graph_degree = graph_degree + a[k] * (1.0 - r[k]) * specific_degree

        combined_distance = torch.zeros_like(U)
        for k in range(K):
            combined_distance = combined_distance + a[k] * r[k] * Yc[k]
            if use_specific_branch:
                combined_distance = combined_distance + a[k] * (1.0 - r[k]) * Ys[k]
        numerator = 2.0 * p.lambda_ * graph_U - combined_distance
        denominator_U = 2.0 * (p.delta + p.lambda_ * graph_degree)
        U = project_columns_to_simplex(
            numerator / (denominator_U[None, :] + 1e-12)
        )

        membership_change = float(
            (
                torch.linalg.matrix_norm(U - U_before_iteration, ord="fro")
                / (torch.linalg.matrix_norm(U_before_iteration, ord="fro") + 1e-12)
            ).item()
        )

        a_history.append(a.detach().cpu())
        r_history.append(r.detach().cpu().clone())
        if iteration == 1 or iteration % 5 == 0:
            membership_norm = torch.sum(U * U, dim=0)
            graph_energy = torch.zeros((), device=device, dtype=dtype)
            for k in range(K):
                common_U, common_degree, _ = _symmetric_graph_product(U, Bc[k], cache_c[k])
                energy = torch.sum(common_degree * membership_norm) - torch.sum(U * common_U)
                graph_energy = graph_energy + a[k] * r[k] * energy
                if use_specific_branch:
                    specific_U, specific_degree, _ = _symmetric_graph_product(U, Bs[k], cache_s[k])
                    energy_s = torch.sum(specific_degree * membership_norm) - torch.sum(U * specific_U)
                    graph_energy = graph_energy + a[k] * (1.0 - r[k]) * energy_s
            entropy_a = torch.sum(a * torch.log(a + 1e-12))
            entropy_r = torch.sum(
                r * torch.log(r + 1e-12)
                + (1.0 - r) * torch.log(1.0 - r + 1e-12)
            )
            # Do not mix pre-projection distortions with post-projection smoothness.
            evidence_term = torch.sum(U * combined_distance)
            value = (
                evidence_term
                + p.lambda_ * graph_energy
                + p.gamma_a * entropy_a
                + p.gamma_r * entropy_r + p.delta * torch.sum(U * U)
            )
            current_monitor = float(value.item())
            monitor.append(current_monitor)
            relative_change = (
                abs(previous_monitor - current_monitor)
                / (abs(previous_monitor) + 1e-12)
                if np.isfinite(previous_monitor)
                else float("inf")
            )
            previous_monitor = current_monitor
            if not p.force_full_iterations and relative_change < p.tol and membership_change < p.tol:
                break

    info = {
        "a": a,
        "r": r,
        "Vc": Vc,
        "Vs": Vs,
        "Ec": Ec,
        "Es": Es,
        "objective": monitor,
        "a_history": a_history,
        "r_history": r_history,
        "iterations": iteration,
        "initialization_seed": initialization_seed,
    }
    return U, {"c": Fc, "s": Fs}, info


@torch.no_grad()
def _run_custom_two_pass(
    X: list[torch.Tensor],
    p1: Stage1Params,
    p2: Stage2Params,
    seed: int,
    stage1_fn: Callable[..., dict[str, Any]],
    stage2_fn: Callable[..., tuple[torch.Tensor, dict[str, Any], dict[str, Any]]],
    initial_r: float,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
    set_seed(seed)
    K = len(X)
    device, dtype = X[0].device, X[0].dtype
    a = torch.ones(K, device=device, dtype=dtype) / float(K)
    r = torch.full((K,), initial_r, device=device, dtype=dtype)
    stage1_previous: Optional[dict[str, Any]] = None
    U: Optional[torch.Tensor] = None
    history: dict[str, list[Any]] = {
        "a": [], "r": [], "stage1_objective": [], "stage2_objective": []
    }
    for _ in range(2):
        out1 = stage1_fn(X, p1, a, r, init=stage1_previous)
        U, _, info2 = stage2_fn(out1, p2, seed, a, r)
        a, r = info2["a"], info2["r"]
        stage1_previous = out1
        history["a"].append(a.detach().cpu())
        history["r"].append(r.detach().cpu())
        history["stage1_objective"].append(out1["objective"])
        history["stage2_objective"].append(info2["objective"])
    if U is None:
        raise RuntimeError("The ablation loop did not execute.")
    return U, out1, {
        "a": a,
        "r": r,
        "history": history,
        "outer_iterations": 2,
        "delta_outer": float("nan"),
        "stage1_objective": out1["objective"],
        "stage2_objective": info2["objective"],
        "seed": seed,
        "optimization_mode": "paper_ablation_isolated",
    }


@torch.no_grad()
def run_ablation_variant(
    X: list[torch.Tensor],
    p1: Stage1Params,
    p2: Stage2Params,
    outer: OuterParams,
    seed: int,
    variant: str,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
    """Local test variant. Never associate these outputs with the historical run IDs."""
    if variant not in PAPER_ABLATIONS:
        raise KeyError("Unknown ablation variant: {}".format(variant))
    if variant == "Full":
        return run_vccg_mafc(X, p1, p2, outer, seed)
    if variant == "Ours-d":
        return run_vccg_mafc(X, p1, p2, OuterParams(max_iter=1, epsilon_out=outer.epsilon_out), seed)
    if variant == "Ours-a":
        return _run_custom_two_pass(
            X, p1, p2, seed,
            stage1_unified_common_relation,
            lambda out1, params, run_seed, a, r: stage2(
                out1, params, run_seed, a0=a, r0=r
            ),
            initial_r=0.5,
        )
    if variant == "Ours-b":
        return _run_custom_two_pass(
            X, p1, p2, seed, stage1,
            lambda out1, params, run_seed, a, r: stage2_controlled_reliability(
                out1, params, run_seed, a, r,
                use_specific_branch=False, update_a=True, update_r=False,
            ),
            initial_r=1.0,
        )
    return _run_custom_two_pass(
        X, p1, p2, seed, stage1,
        lambda out1, params, run_seed, a, r: stage2_controlled_reliability(
            out1, params, run_seed, a, r,
            use_specific_branch=True, update_a=False, update_r=False,
        ),
        initial_r=0.5,
    )
