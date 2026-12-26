"""Common-link control L with separate copies and multipliers."""
from __future__ import annotations
from typing import Any, Optional
import numpy as np, torch
from algo import (Stage1Params, _stage1_state, NUMERICAL_EPSILON, _orthogonal_procrustes,
    project_columns_to_simplex, _simplex_normalize, _prox_l21_rows, _prox_nuclear)

def pooled_projection(num,den):
    return project_columns_to_simplex(sum(num)/(sum(den)+1e-12))

@torch.no_grad()
def stage1(
    X: list[torch.Tensor], p: Stage1Params, a: torch.Tensor, r: torch.Tensor,
    init: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Controlled finite-budget stage I, only the Gc block is tied."""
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

        # Same separate proximal variables as J. Constrain only the primal Gc.
        num=[]; den=[]
        for k in range(K):
            common_gate=r[k];specific_gate=1.-common_gate
            residual_c = Z[k] - As[k] @ (specific_gate * Gs[k])
            den.append(mu + 2.0 * a[k] * (common_gate.square() + p.alpha))
            num.append(2.0 * a[k] * common_gate * (Ac.T @ residual_c)
                       + mu * Hc[k] - Lambda_c[k])
        assert p.exact_simplex and not p.relu_relations
        tied=pooled_projection(num,den)
        Gc=[tied.clone() for k in range(K)]
        for k in range(K):
            common_gate = r[k]
            specific_gate = 1.0 - common_gate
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


