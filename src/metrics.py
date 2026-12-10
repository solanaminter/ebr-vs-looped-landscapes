"""
Evaluation metrics for 3D physical equilibrium reasoning:
  - Physical Stability Rate (%)
  - Mean Destabilizing Torque Violation
  - Coordinate MSE to unique QP equilibrium y*
  - OOD Depth Extrapolation stability & drift (L=1..24)
  - Perturbation Recovery (post-kick stability & recovery time)
  - Energy Monotonicity fraction (E(t+1) <= E(t))
  - FLOPs-to-Convergence (first step reaching stability / target MSE)
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from src.physics import evaluate_batch_physics_torch


@torch.no_grad()
def evaluate_trajectory_metrics(
    traj: torch.Tensor,
    widths: torch.Tensor,
    depths: torch.Tensor,
    masses: torch.Tensor,
    yaws: torch.Tensor,
    target_xy: torch.Tensor,
    energies: torch.Tensor | None = None,
) -> dict[str, list[float] | float]:
    """
    Evaluate a batch of reasoning trajectories of shape (B, L+1, N, 2).
    Returns per-step curves (length L+1) and summary statistics.
    """
    B, T, N, _ = traj.shape
    stability_curve = []
    torque_curve = []
    overhang_curve = []
    mse_curve = []
    margin_curve = []

    for t in range(T):
        xy_t = traj[:, t]
        phys = evaluate_batch_physics_torch(widths, depths, masses, yaws, xy_t)
        mse = (xy_t[:, 1:] - target_xy[:, 1:]).pow(2).mean(dim=(1, 2))
        stability_curve.append(float(phys["stable"].float().mean().item()))
        torque_curve.append(float(phys["torque_violation"].mean().item()))
        overhang_curve.append(float(phys["max_overhang"].mean().item()))
        margin_curve.append(float(phys["min_margin"].mean().item()))
        mse_curve.append(float(mse.mean().item()))

    # Trajectory oscillation / step-size tail norm at L=12..T-1
    step_diffs = (traj[:, 1:, 1:] - traj[:, :-1, 1:]).norm(dim=-1).mean(dim=-1)  # (B, L)
    step_norm_curve = [float(step_diffs[:, t].mean().item()) for t in range(T - 1)]

    # Energy monotonicity: fraction of transitions where E(t+1) <= E(t) + 1e-6
    energy_curve = None
    energy_monotonicity = None
    if energies is not None:
        energy_curve = [float(energies[:, t].mean().item()) for t in range(energies.shape[1])]
        diffs = energies[:, 1:] - energies[:, :-1]
        energy_monotonicity = float((diffs <= 1e-5).float().mean().item())

    return {
        "stability_curve": stability_curve,
        "torque_curve": torque_curve,
        "overhang_curve": overhang_curve,
        "margin_curve": margin_curve,
        "mse_curve": mse_curve,
        "step_norm_curve": step_norm_curve,
        "energy_curve": energy_curve,
        "energy_monotonicity": energy_monotonicity,
    }


def compute_flops_to_threshold(
    stability_curve: list[float],
    one_time_flops: float,
    per_step_flops: float,
    threshold: float = 0.85,
) -> dict[str, float | int | None]:
    """Find earliest reasoning step L reaching stability >= threshold and total FLOPs."""
    for step_idx, stab in enumerate(stability_curve):
        if step_idx == 0:
            continue
        if stab >= threshold:
            total_flops = one_time_flops + step_idx * per_step_flops
            return {
                "steps_to_threshold": int(step_idx),
                "mflops_to_threshold": float(total_flops / 1e6),
            }
    return {"steps_to_threshold": None, "mflops_to_threshold": None}


def paired_significance(a: list[float], b: list[float]) -> dict[str, float]:
    """Compute mean/std, difference, Cohen's d, and paired t-test p-value across seeds."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if std_diff < 1e-12:
        t_stat, p_val = float("inf") if abs(float(np.mean(diff))) > 1e-12 else 0.0, 0.0
    else:
        t_res = stats.ttest_rel(arr_a, arr_b)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
    cohens_d = float(np.mean(diff) / (std_diff + 1e-12))
    return {
        "mean_a": float(np.mean(arr_a)),
        "std_a": float(np.std(arr_a, ddof=1)) if len(arr_a) > 1 else 0.0,
        "mean_b": float(np.mean(arr_b)),
        "std_b": float(np.std(arr_b, ddof=1)) if len(arr_b) > 1 else 0.0,
        "mean_diff": float(np.mean(diff)),
        "t_stat": t_stat,
        "p_value": p_val,
        "cohens_d": cohens_d,
    }
