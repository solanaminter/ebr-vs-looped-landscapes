"""
Physics-verified 3D block-tower equilibrium dataset generator.

Generates thousands of diverse, initially unstable 3D rigid-body towers with heterogeneous
block dimensions, densities/masses, and yaw orientations, paired with their exact unique
minimum-displacement equilibrium target y* computed via convex QP projection.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.physics import evaluate_tower_physics_np, project_to_equilibrium


def generate_tower_dataset(
    n_samples: int,
    n_blocks: int = 8,
    seed: int = 42,
    margin: float = 0.04,
) -> dict[str, np.ndarray]:
    """
    Generate n_samples initially unstable 3D block towers and their exact equilibrium targets.
    """
    rng = np.random.default_rng(seed)

    widths = np.zeros((n_samples, n_blocks), dtype=np.float32)
    depths = np.zeros((n_samples, n_blocks), dtype=np.float32)
    heights = np.zeros((n_samples, n_blocks), dtype=np.float32)
    masses = np.zeros((n_samples, n_blocks), dtype=np.float32)
    densities = np.zeros((n_samples, n_blocks), dtype=np.float32)
    yaws = np.zeros((n_samples, n_blocks), dtype=np.float32)
    init_xy = np.zeros((n_samples, n_blocks, 2), dtype=np.float32)
    target_xy = np.zeros((n_samples, n_blocks, 2), dtype=np.float32)

    count = 0
    attempts = 0
    while count < n_samples:
        attempts += 1
        # Mix architectural archetypes for rich physical diversity:
        # 0: tapered/pyramid-ish, 1: random heterogeneous, 2: narrow pedestal / heavy top, 3: cantilever
        archetype = count % 4

        if archetype == 0:
            w = rng.uniform(0.75, 1.35, size=n_blocks) * np.linspace(1.15, 0.78, n_blocks)
            d = rng.uniform(0.75, 1.35, size=n_blocks) * np.linspace(1.15, 0.78, n_blocks)
            rho = rng.uniform(0.7, 2.2, size=n_blocks)
        elif archetype == 1:
            w = rng.uniform(0.65, 1.35, size=n_blocks)
            d = rng.uniform(0.65, 1.35, size=n_blocks)
            rho = rng.uniform(0.5, 2.8, size=n_blocks)
        elif archetype == 2:
            # Narrow lower pedestal with heavier upper blocks (hardest CoM coupling!)
            w = rng.uniform(0.65, 1.15, size=n_blocks)
            w[:2] = rng.uniform(0.75, 1.05, size=2)
            d = rng.uniform(0.65, 1.15, size=n_blocks)
            d[:2] = rng.uniform(0.75, 1.05, size=2)
            rho = rng.uniform(0.8, 1.5, size=n_blocks)
            rho[n_blocks // 2 :] *= rng.uniform(1.6, 2.8, size=n_blocks - n_blocks // 2)
        else:
            # Elongated rectangular beams with alternating yaw
            w = rng.uniform(0.95, 1.50, size=n_blocks)
            d = rng.uniform(0.60, 0.95, size=n_blocks)
            rho = rng.uniform(0.7, 2.4, size=n_blocks)

        h = rng.uniform(0.28, 0.44, size=n_blocks)
        m = w * d * h * rho
        # Normalize mean block mass around 1.0 for clean conditioning
        m = m / np.mean(m)

        if archetype == 3:
            yaw = rng.uniform(-np.pi / 4, np.pi / 4, size=n_blocks)
        else:
            yaw = rng.uniform(-np.pi / 6, np.pi / 6, size=n_blocks)
        yaw[0] = 0.0

        # Sample an initially unstable horizontal layout (cumulative random walk + drift)
        xy0 = np.zeros((n_blocks, 2), dtype=np.float64)
        drift = rng.normal(0.0, 0.22, size=(2,))
        step_noise = rng.normal(0.0, 0.38, size=(n_blocks - 1, 2))
        for i in range(1, n_blocks):
            xy0[i] = xy0[i - 1] * 0.72 + drift + step_noise[i - 1]
        xy0 = np.clip(xy0, -1.6, 1.6)
        xy0[0] = 0.0

        # Reject trivially already-stable initial towers so every puzzle requires real reasoning
        init_phys = evaluate_tower_physics_np(w, d, m, yaw, xy0)
        if init_phys["max_overhang"] < 0.08:
            continue

        # Compute exact unique minimum-displacement equilibrium via QP
        y_star = project_to_equilibrium(w, d, m, yaw, xy0, margin=margin)
        star_phys = evaluate_tower_physics_np(w, d, m, yaw, y_star)
        if not star_phys["stable"]:
            continue

        widths[count] = w
        depths[count] = d
        heights[count] = h
        masses[count] = m
        densities[count] = rho
        yaws[count] = yaw
        init_xy[count] = xy0
        target_xy[count] = y_star
        count += 1

    return {
        "widths": widths,
        "depths": depths,
        "heights": heights,
        "masses": masses,
        "densities": densities,
        "yaws": yaws,
        "init_xy": init_xy,
        "target_xy": target_xy,
    }


class TowerEquilibriumDataset(Dataset):
    """PyTorch Dataset wrapping physics-verified 3D block-tower equilibrium puzzles."""

    def __init__(self, data: dict[str, np.ndarray]):
        self.widths = torch.from_numpy(data["widths"]).float()
        self.depths = torch.from_numpy(data["depths"]).float()
        self.heights = torch.from_numpy(data["heights"]).float()
        self.masses = torch.from_numpy(data["masses"]).float()
        self.densities = torch.from_numpy(data["densities"]).float()
        self.yaws = torch.from_numpy(data["yaws"]).float()
        self.init_xy = torch.from_numpy(data["init_xy"]).float()
        self.target_xy = torch.from_numpy(data["target_xy"]).float()

        B, N = self.widths.shape
        level = torch.linspace(0.0, 1.0, N).unsqueeze(0).expand(B, N)
        # Per-block static feature vector (9 dims):
        # [w, d, h, m, cos(yaw), sin(yaw), init_x, init_z, norm_level]
        self.features = torch.stack(
            [
                self.widths,
                self.depths,
                self.heights,
                self.masses,
                torch.cos(self.yaws),
                torch.sin(self.yaws),
                self.init_xy[:, :, 0],
                self.init_xy[:, :, 1],
                level,
            ],
            dim=-1,
        )

    def __len__(self) -> int:
        return self.widths.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "features": self.features[idx],
            "widths": self.widths[idx],
            "depths": self.depths[idx],
            "heights": self.heights[idx],
            "masses": self.masses[idx],
            "yaws": self.yaws[idx],
            "init_xy": self.init_xy[idx],
            "target_xy": self.target_xy[idx],
        }
