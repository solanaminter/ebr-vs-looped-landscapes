"""
Generate publication-quality figures (300 DPI PNG + crisp SVG) from real experiment results.

Outputs to figures/ AND copies to blog/public/figures/:
  1. fig1_depth_extrapolation.{png,svg}
  2. fig2_perturbation_recovery.{png,svg}
  3. fig3_energy_landscape_monotonicity.{png,svg}
  4. fig4_flops_ood_ablations.{png,svg}
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication typography & colorblind-safe Okabe-Ito inspired palette
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "figure.dpi": 150,
    }
)

COLORS = {
    "ebr_no_contrastive": "#0284C7", # Primary EBR (Hopfield + Unrolled GD): Ocean blue
    "ebr_hopfield": "#6366F1",       # EBR (+ Isotropic Contrastive): Indigo
    "ebr_undamped": "#0D9488",       # EBR (+ Contrastive, Undamped): Teal
    "ebr_no_hopfield": "#94A3B8",    # EBR (+ Contrastive, No Hopfield): Slate
    "looped_transformer": "#E11D48", # Crimson / coral
    "looped_noise_reg": "#F59E0B",   # Amber
    "ff_transformer": "#475569",     # Charcoal
}

LABELS = {
    "ebr_no_contrastive": "EBR (Hopfield + Unrolled GD)",
    "ebr_hopfield": "EBR (+ Isotropic Contrastive)",
    "ebr_undamped": "EBR (+ Contrastive, Undamped)",
    "ebr_no_hopfield": "EBR (+ Contrastive, No Hopfield)",
    "looped_transformer": "Looped Transformer",
    "looped_noise_reg": "Looped + Noise Reg",
    "ff_transformer": "Feedforward Transformer",
}


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {out_dir / name}.{{png,svg}}")


def plot_fig1_depth_extrapolation(summary: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    steps = np.arange(0, 25)

    order = [
        ("ebr_no_contrastive", "-", "o", 2.5),
        ("looped_transformer", "-", "^", 2.4),
        ("looped_noise_reg", "-.", "D", 1.9),
        ("ff_transformer", ":", None, 2.0),
        ("ebr_hopfield", "--", "s", 1.7),
    ]

    for ax in (ax1, ax2):
        ax.axvspan(6, 24, color="#F8FAFC", alpha=0.95, zorder=0)
        ax.axvline(6, color="#64748B", linestyle="--", linewidth=1.3, zorder=1)
        ax.grid(True, linestyle="-", alpha=0.7, zorder=0)

    for key, ls, mk, lw in order:
        c = summary[key]["curves_clean_8"]
        stab_m = np.array(c["stability"]["mean"]) * 100.0
        stab_s = np.array(c["stability"]["std"]) * 100.0
        tq_m = np.array(c["torque"]["mean"])
        tq_s = np.array(c["torque"]["std"])

        if key == "ff_transformer":
            # Horizontal baseline from L=1..24
            ax1.plot(steps[1:], stab_m[1:], color=COLORS[key], ls=ls, lw=lw, label=LABELS[key], zorder=2)
            ax2.plot(steps[1:], tq_m[1:], color=COLORS[key], ls=ls, lw=lw, label=LABELS[key], zorder=2)
        else:
            ax1.plot(
                steps, stab_m, color=COLORS[key], ls=ls, lw=lw,
                marker=mk, markevery=3, markersize=5.2, label=LABELS[key], zorder=3
            )
            ax1.fill_between(steps, stab_m - stab_s, np.minimum(100.0, stab_m + stab_s), color=COLORS[key], alpha=0.14, zorder=2)

            ax2.plot(
                steps, tq_m, color=COLORS[key], ls=ls, lw=lw,
                marker=mk, markevery=3, markersize=5.2, label=LABELS[key], zorder=3
            )
            ax2.fill_between(steps, np.maximum(0.0, tq_m - tq_s), tq_m + tq_s, color=COLORS[key], alpha=0.14, zorder=2)

    ax1.text(6.4, 8.0, "OOD Depth Extrapolation\n(Trained at L = 6)", fontsize=8.8, color="#475569", fontweight="bold")
    ax1.set_title("A. Physical Stability Rate Across Reasoning Depth")
    ax1.set_xlabel("Reasoning Steps (L)")
    ax1.set_ylabel("Physically Stable Towers (%)")
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 104)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_title("B. Mean Destabilizing Torque Violation (Lower is Better)")
    ax2.set_xlabel("Reasoning Steps (L)")
    ax2.set_ylabel("Mean Tipping Torque Violation")
    ax2.set_xlim(0, 24)
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "OOD Reasoning Depth Extrapolation on 3D Rigid-Body Equilibrium (3 Seeds, Mean ± SD)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_depth_extrapolation")


def plot_fig2_perturbation_recovery(summary: dict, stats_tests: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    steps = np.arange(0, 25)

    # Panel A: Kick at t=8 (sigma = 0.50)
    ax1.axvline(8, color="#DC2626", linestyle="--", linewidth=1.6, zorder=2)
    ax1.axvspan(8, 24, color="#FEF2F2", alpha=0.45, zorder=0)
    ax1.grid(True, alpha=0.7, zorder=0)

    for key, ls, mk in [
        ("ebr_no_contrastive", "-", "o"),
        ("ebr_hopfield", "--", "s"),
        ("looped_transformer", "-", "^"),
        ("looped_noise_reg", "-.", "D"),
    ]:
        c = summary[key]["curves_kick_0.50"]["stability"]
        m = np.array(c["mean"]) * 100.0
        s = np.array(c["std"]) * 100.0
        ax1.plot(steps, m, color=COLORS[key], ls=ls, lw=2.3, marker=mk, markevery=2, markersize=5.0, label=LABELS[key], zorder=3)
        ax1.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=COLORS[key], alpha=0.14, zorder=2)

    ax1.annotate(
        "Perturbation Kick\n(t = 8, σ = 0.50)",
        xy=(8, 18),
        xytext=(10.2, 12),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color="#B91C1C",
    )
    ax1.set_title("A. Perturbation Recovery Trajectory (Kick at L = 8)")
    ax1.set_xlabel("Reasoning Steps (L)")
    ax1.set_ylabel("Physically Stable Towers (%)")
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 104)
    ax1.legend(loc="lower right", fontsize=8.4)

    # Panel B: Grouped bar across kick magnitudes sigma in {0.0, 0.25, 0.50, 0.75}
    sigmas = ["0.00 (Clean)", "0.25", "0.50", "0.75"]
    keys = ["ebr_no_contrastive", "ebr_hopfield", "looped_noise_reg", "looped_transformer"]
    x = np.arange(len(sigmas))
    w = 0.19

    for idx, key in enumerate(keys):
        s_dict = summary[key]
        means = [
            s_dict["stab_L24"]["mean"] * 100,
            s_dict["kick_0.25_L24"]["mean"] * 100,
            s_dict["kick_0.50_L24"]["mean"] * 100,
            s_dict["kick_0.75_L24"]["mean"] * 100,
        ]
        stds = [
            s_dict["stab_L24"]["std"] * 100,
            s_dict["kick_0.25_L24"]["std"] * 100,
            s_dict["kick_0.50_L24"]["std"] * 100,
            s_dict["kick_0.75_L24"]["std"] * 100,
        ]
        ax2.bar(
            x + (idx - 1.5) * w,
            means,
            width=w,
            yerr=stds,
            capsize=3,
            color=COLORS[key],
            edgecolor="white",
            linewidth=0.6,
            label=LABELS[key],
            zorder=3,
        )

    ax2.grid(True, axis="y", alpha=0.7, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sigmas)
    ax2.set_xlabel("Perturbation Kick Magnitude (σ at t = 8)")
    ax2.set_ylabel("Final Stability at L = 24 (%)")
    ax2.set_ylim(0, 110)
    p_val = stats_tests["ebr_unrolled_vs_looped_kick050_L24"]["p_value"]
    p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.4f}"
    ax2.set_title(f"B. Recovery Robustness Across Kick Scales ({p_str})")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Attractor Resilience Under Mid-Reasoning Perturbation Kicks",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_perturbation_recovery")


def plot_fig3_energy_landscape_monotonicity(summary: dict, showcase: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: Real 2D contour of learned EBR energy surface + EBR vs Looped perturbed trajectories
    case = showcase[0]
    surf = case["surface"]
    lim = surf["bound"]
    grid_n = surf["grid_n"]
    Z = np.array(surf["values"], dtype=np.float64)
    xs = np.linspace(-lim, lim, grid_n)
    zs = np.linspace(-lim, lim, grid_n)
    X, Y = np.meshgrid(xs, zs)

    levels = np.linspace(Z.min(), np.percentile(Z, 96), 22)
    cf = ax1.contourf(X, Y, Z, levels=levels, cmap="viridis_r", alpha=0.88)
    ax1.contour(X, Y, Z, levels=levels[::2], colors="white", linewidths=0.45, alpha=0.45)
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
    cbar.set_label("Learned Energy E_θ(x, y)", fontsize=9.2)

    ebr_uv = np.array(case["trajectories"]["ebr_kick"]["uv"])
    loop_uv = np.array(case["trajectories"]["looped_kick"]["uv"])

    ax1.plot(loop_uv[:, 0], loop_uv[:, 1], color="#FB7185", lw=2.2, ls="-", marker="^", markevery=3, ms=5.0, label="Looped (Kick @ t=8)", zorder=4)
    ax1.plot(ebr_uv[:, 0], ebr_uv[:, 1], color="#38BDF8", lw=2.5, ls="-", marker="o", markevery=3, ms=5.0, label="EBR (Kick @ t=8)", zorder=5)
    # Mark equilibrium y* at (0, 0), start, and kick
    ax1.scatter([0.0], [0.0], color="#FACC15", edgecolor="black", s=110, marker="*", zorder=7, label="Exact QP Equilibrium y*")
    ax1.scatter([ebr_uv[0, 0]], [ebr_uv[0, 1]], color="white", edgecolor="black", s=55, marker="s", zorder=6, label="Initial Unstable Tower")
    ax1.scatter([ebr_uv[8, 0]], [ebr_uv[8, 1]], color="#EF4444", edgecolor="white", s=70, marker="X", zorder=7, label="Kick State (t = 8)")

    ax1.set_title(f"A. Learned Energy Basin & Rollouts ({case['title']})")
    ax1.set_xlabel("Principal Trajectory Axis u₁")
    ax1.set_ylabel("Principal Trajectory Axis u₂")
    ax1.legend(loc="upper right", fontsize=7.8, facecolor="white", framealpha=0.92)

    # Panel B: Mean energy E_theta(x, y^(t)) across steps (clean & perturbed)
    steps = np.arange(0, 25)
    ebr_clean_e = np.array(summary["ebr_no_contrastive"]["curves_clean_8"]["energy"]["mean"])
    ebr_clean_s = np.array(summary["ebr_no_contrastive"]["curves_clean_8"]["energy"]["std"])
    ebr_kick_e = np.array(summary["ebr_no_contrastive"]["curves_kick_0.50"]["energy"]["mean"])
    loop_clean_e = np.array(summary["looped_transformer"]["curves_clean_8"]["energy"]["mean"])
    loop_clean_s = np.array(summary["looped_transformer"]["curves_clean_8"]["energy"]["std"])
    loop_kick_e = np.array(summary["looped_transformer"]["curves_kick_0.50"]["energy"]["mean"])

    ax2.axvline(8, color="#DC2626", linestyle=":", linewidth=1.3, alpha=0.8)
    ax2.grid(True, alpha=0.7)

    mono_ebr = summary["ebr_no_contrastive"]["energy_monotonicity"]["mean"] * 100.0
    mono_loop = summary["looped_transformer"]["energy_monotonicity"]["mean"] * 100.0

    ax2.plot(steps, ebr_clean_e, color=COLORS["ebr_no_contrastive"], lw=2.5, marker="o", markevery=3, ms=5, label=f"EBR Clean (Mono: {mono_ebr:.1f}%)")
    ax2.fill_between(steps, ebr_clean_e - ebr_clean_s, ebr_clean_e + ebr_clean_s, color=COLORS["ebr_no_contrastive"], alpha=0.14)
    ax2.plot(steps, ebr_kick_e, color="#0EA5E9", lw=1.9, ls="--", label="EBR Perturbed (Kick @ t=8)")

    ax2.plot(steps, loop_clean_e, color=COLORS["looped_transformer"], lw=2.3, marker="^", markevery=3, ms=5, label=f"Looped Clean (Mono: {mono_loop:.1f}%)")
    ax2.fill_between(steps, loop_clean_e - loop_clean_s, loop_clean_e + loop_clean_s, color=COLORS["looped_transformer"], alpha=0.14)
    ax2.plot(steps, loop_kick_e, color="#FB7185", lw=1.8, ls="--", label="Looped Perturbed (Kick @ t=8)")

    ax2.set_title("B. Lyapunov Energy Trajectory Across Reasoning Steps")
    ax2.set_xlabel("Reasoning Steps (L)")
    ax2.set_ylabel("Mean Learned Energy E_θ(x, y^(t))")
    ax2.set_xlim(0, 24)
    ax2.legend(loc="upper right", fontsize=8.1)

    fig.suptitle(
        "Learned Hopfield/EBR Energy Landscape vs. Unconstrained Looped Dynamics",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_energy_landscape_monotonicity")


def plot_fig4_flops_ood_ablations(summary: dict, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Stability vs Total Compute (MFLOPs) Pareto Curve (L=1..24)
    ax1.grid(True, alpha=0.7)
    for key, mk, ls in [
        ("ebr_no_contrastive", "o", "-"),
        ("ebr_hopfield", "s", "--"),
        ("looped_transformer", "^", "-"),
        ("looped_noise_reg", "D", "-."),
    ]:
        ot = summary[key]["flops"]["one_time_mflops"]
        ps = summary[key]["flops"]["per_step_mflops"]
        steps = np.arange(1, 25)
        mflops = ot + steps * ps
        stab = np.array(summary[key]["curves_clean_8"]["stability"]["mean"][1:]) * 100.0
        ax1.plot(mflops, stab, color=COLORS[key], lw=2.2, ls=ls, marker=mk, markevery=3, ms=4.8, label=LABELS[key])

    # Single point for FF-Transformer
    ff_mf = summary["ff_transformer"]["flops"]["one_time_mflops"]
    ff_st = summary["ff_transformer"]["stab_L6"]["mean"] * 100.0
    ax1.scatter([ff_mf], [ff_st], color=COLORS["ff_transformer"], s=95, marker="P", zorder=6, label="Feedforward (Fixed)")

    ax1.set_title("A. Compute-Stability Frontier (MFLOPs)")
    ax1.set_xlabel("Total Inference Compute (MFLOPs / Tower)")
    ax1.set_ylabel("Physically Stable Towers (%)")
    ax1.set_ylim(0, 104)
    ax1.legend(loc="lower right", fontsize=7.6)

    # Panel B: Zero-Shot OOD 10-Block Tower Generalization
    steps = np.arange(0, 25)
    ax2.axvline(6, color="#64748B", ls="--", lw=1.2)
    ax2.grid(True, alpha=0.7)
    for key, mk, ls in [
        ("ebr_no_contrastive", "o", "-"),
        ("looped_noise_reg", "D", "-."),
        ("looped_transformer", "^", "-"),
        ("ff_transformer", None, ":"),
        ("ebr_hopfield", "s", "--"),
    ]:
        c = summary[key]["curves_ood_10"]["stability"]
        m = np.array(c["mean"]) * 100.0
        s = np.array(c["std"]) * 100.0
        if key == "ff_transformer":
            ax2.plot(steps[1:], m[1:], color=COLORS[key], ls=ls, lw=1.9, label=LABELS[key])
        else:
            ax2.plot(steps, m, color=COLORS[key], ls=ls, lw=2.2, marker=mk, markevery=3, ms=4.8, label=LABELS[key])
            ax2.fill_between(steps, np.maximum(0, m - s), np.minimum(100, m + s), color=COLORS[key], alpha=0.13)
    ax2.set_title("B. Zero-Shot OOD 10-Block Towers")
    ax2.set_xlabel("Reasoning Steps (L)")
    ax2.set_ylabel("Physically Stable Towers (%)")
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 104)
    ax2.legend(loc="lower right", fontsize=7.6)

    # Panel C: Ablation comparison (L=24 Clean vs Kick 0.50 Recovery)
    ablation_order = [
        "ebr_no_contrastive",
        "ff_transformer",
        "looped_noise_reg",
        "looped_transformer",
        "ebr_hopfield",
        "ebr_undamped",
        "ebr_no_hopfield",
    ]
    y_pos = np.arange(len(ablation_order))
    h = 0.36
    clean_vals = [summary[k]["stab_L24"]["mean"] * 100 for k in ablation_order]
    clean_errs = [summary[k]["stab_L24"]["std"] * 100 for k in ablation_order]
    kick_vals = [summary[k]["kick_0.50_L24"]["mean"] * 100 for k in ablation_order]
    kick_errs = [summary[k]["kick_0.50_L24"]["std"] * 100 for k in ablation_order]
    short_labels = [
        "EBR (Hopfield Unrolled)",
        "Feedforward (Fixed)",
        "Looped + NoiseReg",
        "Looped (Std)",
        "EBR (+Iso. Contrastive)",
        "EBR (+Contr. Undamped)",
        "EBR (+Contr. No-Hopf.)",
    ]

    ax3.barh(y_pos - h / 2, clean_vals, height=h, xerr=clean_errs, capsize=2.5, color="#0284C7", label="Clean L=24", zorder=3)
    ax3.barh(y_pos + h / 2, kick_vals, height=h, xerr=kick_errs, capsize=2.5, color="#F59E0B", label="Kick σ=0.50 @ L=24", zorder=3)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(short_labels, fontsize=8.8)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 108)
    ax3.set_xlabel("Physical Stability Rate (%)")
    ax3.set_title("C. Architecture & Objective Ablations")
    ax3.grid(True, axis="x", alpha=0.7, zorder=0)
    ax3.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Compute Efficiency, Zero-Shot Tower Scaling, and Component Ablations (3 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_flops_ood_ablations")


def main() -> None:
    res_path = Path("results/experiment_results.json")
    show_path = Path("results/threejs_showcase.json")
    data = json.loads(res_path.read_text())
    showcase = json.loads(show_path.read_text())

    out_dir = Path("figures")
    print("Generating publication-quality figures...")
    plot_fig1_depth_extrapolation(data["summary"], out_dir)
    plot_fig2_perturbation_recovery(data["summary"], data["stats_tests"], out_dir)
    plot_fig3_energy_landscape_monotonicity(data["summary"], showcase, out_dir)
    plot_fig4_flops_ood_ablations(data["summary"], out_dir)

    # Copy figures into blog/public/figures/ if blog directory exists
    blog_fig_dir = Path("blog/public/figures")
    blog_fig_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*"):
        shutil.copy2(f, blog_fig_dir / f.name)
    print(f"Copied all figures to {blog_fig_dir}/")


if __name__ == "__main__":
    main()
