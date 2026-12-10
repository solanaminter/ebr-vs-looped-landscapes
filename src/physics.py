"""
Exact 3D rigid-body block-tower static equilibrium physics engine.

A tower consists of N rigid rectangular blocks stacked vertically (i = 0 bottom, i = N-1 top).
Block i has dimensions (w_i, d_i, h_i), mass m_i, yaw angle theta_i, and horizontal center (x_i, z_i).
Block 0 is anchored on the ground at (0, 0).

For every interface k in {1, ..., N-1} between supporting block (k-1) and supported block k,
the cumulative upper sub-tower U_k = {k, ..., N-1} has total mass M_k = sum_{j>=k} m_j and
center of mass (com_x_k, com_z_k) = (1/M_k) sum_{j>=k} m_j (x_j, z_j).

Static equilibrium holds iff for every interface k:
  1. (com_x_k, com_z_k) lies strictly inside the oriented bounding box of block (k-1), AND
  2. (com_x_k, com_z_k) lies strictly inside the oriented bounding box of block k
     (equivalently inside the intersection support polygon S_k = OBB(k-1) \cap OBB(k)).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

try:
    import torch
except ImportError:
    torch = None


def build_equilibrium_constraints(
    widths: np.ndarray,
    depths: np.ndarray,
    masses: np.ndarray,
    yaws: np.ndarray,
    margin: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact linear inequality constraints A @ y <= b for 3D static equilibrium
    of an N-block tower with block 0 fixed at (0, 0).

    y is ordered as [x_1, z_1, x_2, z_2, ..., x_{N-1}, z_{N-1}] in R^{2*(N-1)}.
    """
    n_blocks = len(widths)
    dim = 2 * (n_blocks - 1)
    rows = []
    rhs = []

    for k in range(1, n_blocks):
        upper_masses = masses[k:]
        m_total = float(np.sum(upper_masses))

        # CoM_k = sum_{j=k}^{N-1} (m_j / M_k) * p_j
        # Constraint 1: CoM_k inside OBB(k-1) with margin
        # Constraint 2: CoM_k inside OBB(k) with margin
        for ref_idx in (k - 1, k):
            c = float(np.cos(yaws[ref_idx]))
            s = float(np.sin(yaws[ref_idx]))
            hw = max(0.01, float(widths[ref_idx]) * 0.5 - margin)
            hd = max(0.01, float(depths[ref_idx]) * 0.5 - margin)

            # Local u = (dx)*c + (dz)*s in [-hw, hw]
            # Local v = -(dx)*s + (dz)*c in [-hd, hd]
            for axis_vec, limit in (((c, s), hw), ((-s, c), hd)):
                ax, az = axis_vec
                row = np.zeros(dim, dtype=np.float64)
                for j in range(k, n_blocks):
                    w_j = float(masses[j]) / m_total
                    row[2 * (j - 1)] += w_j * ax
                    row[2 * (j - 1) + 1] += w_j * az
                if ref_idx > 0:
                    row[2 * (ref_idx - 1)] -= ax
                    row[2 * (ref_idx - 1) + 1] -= az

                # +row @ y <= limit and -row @ y <= limit
                rows.append(row)
                rhs.append(limit)
                rows.append(-row)
                rhs.append(limit)

    return np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64)


def project_to_equilibrium(
    widths: np.ndarray,
    depths: np.ndarray,
    masses: np.ndarray,
    yaws: np.ndarray,
    init_xy: np.ndarray,
    margin: float = 0.04,
) -> np.ndarray:
    """
    Compute the unique minimum-displacement 3D equilibrium configuration y*
    solving min_{y} 0.5 ||y - y_init||^2  s.t.  A y <= b (block 0 fixed at (0,0)).

    Returns array of shape (N, 2) with row 0 = [0.0, 0.0].
    """
    n_blocks = len(widths)
    A, b = build_equilibrium_constraints(widths, depths, masses, yaws, margin=margin)
    y0_flat = init_xy[1:].reshape(-1).astype(np.float64)

    # Fast check: already strictly feasible?
    if np.all(A @ y0_flat <= b - 1e-7):
        out = init_xy.copy().astype(np.float64)
        out[0] = 0.0
        return out

    # Solve strictly convex QP via dual projected gradient / SLSQP
    # SLSQP with exact Jacobian is fast and accurate to 1e-8 for dim <= 24.
    def obj(y: np.ndarray) -> float:
        d = y - y0_flat
        return 0.5 * float(np.dot(d, d))

    def jac(y: np.ndarray) -> np.ndarray:
        return y - y0_flat

    constraints = {
        "type": "ineq",
        "fun": lambda y: b - A @ y,
        "jac": lambda y: -A,
    }
    res = minimize(
        obj,
        x0=np.zeros_like(y0_flat),
        jac=jac,
        method="SLSQP",
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 300},
    )

    y_sol = res.x
    # If slight numerical tolerance violation, shrink gently toward origin (strictly feasible)
    viol = np.max(A @ y_sol - b)
    if viol > 1e-6:
        # Binary search along segment [0, y_sol] to guarantee exact feasibility
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if np.all(A @ (mid * y_sol) <= b - 1e-6):
                lo = mid
            else:
                hi = mid
        y_sol = lo * y_sol

    out = np.zeros((n_blocks, 2), dtype=np.float64)
    out[1:] = y_sol.reshape(n_blocks - 1, 2)
    return out


def evaluate_tower_physics_np(
    widths: np.ndarray,
    depths: np.ndarray,
    masses: np.ndarray,
    yaws: np.ndarray,
    xy: np.ndarray,
    tol: float = 1e-4,
) -> dict[str, float | bool | list[float]]:
    """
    Exact 3D static equilibrium check for a single tower configuration xy of shape (N, 2).

    Returns:
      - stable: bool (True iff every interface has zero overhang violation within tol)
      - torque_violation: mean destabilizing torque proxy across interfaces (0 iff stable)
      - max_overhang: worst-case CoM overhang distance across interfaces
      - min_margin: smallest safety margin across interfaces (positive = stable, negative = toppling)
      - interface_overhangs: list of length N-1
    """
    n_blocks = len(widths)
    pos = xy.copy().astype(np.float64)
    pos[0] = 0.0

    overhangs = []
    torques = []
    margins = []

    for k in range(1, n_blocks):
        upper_m = masses[k:]
        m_tot = float(np.sum(upper_m))
        com_x = float(np.sum(upper_m * pos[k:, 0]) / m_tot)
        com_z = float(np.sum(upper_m * pos[k:, 1]) / m_tot)

        k_overhang = 0.0
        k_margin = float("inf")
        for ref_idx in (k - 1, k):
            c = float(np.cos(yaws[ref_idx]))
            s = float(np.sin(yaws[ref_idx]))
            dx = com_x - float(pos[ref_idx, 0])
            dz = com_z - float(pos[ref_idx, 1])
            u = dx * c + dz * s
            v = -dx * s + dz * c
            hw = float(widths[ref_idx]) * 0.5
            hd = float(depths[ref_idx]) * 0.5

            mu = hw - abs(u)
            mv = hd - abs(v)
            k_margin = min(k_margin, mu, mv)
            ov = float(np.hypot(max(0.0, -mu), max(0.0, -mv)))
            k_overhang = max(k_overhang, ov)

        overhangs.append(k_overhang)
        torques.append(m_tot * k_overhang)
        margins.append(k_margin)

    max_ov = float(max(overhangs)) if overhangs else 0.0
    mean_torque = float(np.mean(torques)) if torques else 0.0
    min_margin = float(min(margins)) if margins else 0.0

    return {
        "stable": bool(max_ov <= tol),
        "torque_violation": mean_torque,
        "max_overhang": max_ov,
        "min_margin": min_margin,
        "interface_overhangs": overhangs,
    }


def evaluate_batch_physics_torch(
    widths: torch.Tensor,
    depths: torch.Tensor,
    masses: torch.Tensor,
    yaws: torch.Tensor,
    xy: torch.Tensor,
    tol: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """
    Vectorized exact 3D static equilibrium evaluation on GPU/CPU.
    Inputs:
      widths, depths, masses, yaws: (B, N)
      xy: (B, N, 2)
    Returns dict of per-sample tensors of shape (B,):
      stable (bool), torque_violation (float), max_overhang (float), min_margin (float)
    """
    B, N = widths.shape
    pos = xy.clone()
    pos[:, 0, :] = 0.0

    cos_y = torch.cos(yaws)
    sin_y = torch.sin(yaws)

    overhangs = []
    torques = []
    margins = []

    for k in range(1, N):
        upper_m = masses[:, k:]  # (B, N-k)
        m_tot = upper_m.sum(dim=1, keepdim=True).clamp(min=1e-8)  # (B, 1)
        com = (upper_m.unsqueeze(-1) * pos[:, k:, :]).sum(dim=1) / m_tot  # (B, 2)

        k_ov = torch.zeros(B, device=xy.device, dtype=xy.dtype)
        k_margin = torch.full((B,), 1e6, device=xy.device, dtype=xy.dtype)

        for ref_idx in (k - 1, k):
            c = cos_y[:, ref_idx]
            s = sin_y[:, ref_idx]
            dx = com[:, 0] - pos[:, ref_idx, 0]
            dz = com[:, 1] - pos[:, ref_idx, 1]
            u = dx * c + dz * s
            v = -dx * s + dz * c
            hw = widths[:, ref_idx] * 0.5
            hd = depths[:, ref_idx] * 0.5

            mu = hw - u.abs()
            mv = hd - v.abs()
            k_margin = torch.minimum(k_margin, torch.minimum(mu, mv))
            ov = torch.sqrt(torch.clamp(-mu, min=0.0) ** 2 + torch.clamp(-mv, min=0.0) ** 2 + 1e-12)
            ov = torch.where((mu >= 0) & (mv >= 0), torch.zeros_like(ov), ov)
            k_ov = torch.maximum(k_ov, ov)

        overhangs.append(k_ov)
        torques.append(m_tot.squeeze(-1) * k_ov)
        margins.append(k_margin)

    overhangs_t = torch.stack(overhangs, dim=1)  # (B, N-1)
    torques_t = torch.stack(torques, dim=1)      # (B, N-1)
    margins_t = torch.stack(margins, dim=1)      # (B, N-1)

    max_ov = overhangs_t.max(dim=1).values
    mean_torque = torques_t.mean(dim=1)
    min_margin = margins_t.min(dim=1).values
    stable = max_ov <= tol

    return {
        "stable": stable,
        "torque_violation": mean_torque,
        "max_overhang": max_ov,
        "min_margin": min_margin,
    }
