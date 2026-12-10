# Energy Landscapes of Reasoning: Trainable Hopfield/EBR Attractors vs. Looped Transformers on 3D Physical Equilibrium

> **Core Finding:** On exact 3D rigid-body block-tower equilibrium (14,200 convex-QP-verified towers, 3 seeds on Modal A10G GPUs), parameter-matched **Energy-Based Reasoners (EBR: Hopfield + Unrolled Damped GD, 880K params)** achieve **53.4 ± 4.5%** physical stability at **4× out-of-distribution reasoning depth (`L = 24`)**, **100.0% monotone Lyapunov energy descent**, and **53.3 ± 4.5%** full recovery from mid-reasoning perturbation kicks (`σ = 0.50` at `L = 8`), whereas parameter-matched **Looped Transformers (997K params)** collapse from **38.5%** (`L = 6`) to **15.4 ± 8.3%** (`L = 24`, *p* = 0.0195) and **0.1 ± 0.1%** under perturbation kicks (*p* = 0.0024, Cohen's *d* = 11.8).

[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-0284C7?style=flat-square)](paper/main.pdf)
[![Interactive Blog](https://img.shields.io/badge/Interactive_3D_Blog-Vercel_Ready-38BDF8?style=flat-square)](blog/)
[![Modal GPU](https://img.shields.io/badge/Compute-Modal_A10G_GPU-7C3AED?style=flat-square)](modal_run.py)

---

## Headline Results (3-Seed Mean ± Std, 2,000 8-Block & 1,000 OOD 10-Block Towers)

All iterative models are trained at fixed depth **`L_train = 6`** with **zero physics oracle access** during training or inference, and evaluated up to **`L = 24`** (4× OOD depth), under mid-reasoning displacement kicks (`σ = 0.50` at `L = 8`), and zero-shot on deeper **10-block** towers.

| Model / Ablation | Params | MFLOPs / Step | Stab `L=6` (%) | Stab `L=24` (%) | Torque `L=24` | Kick `σ=0.50` (%) | OOD 10-Block (%) | Energy Mono (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EBR (Hopfield + Unrolled GD)** | **879,669** | 20.02 | **52.4 ± 3.3** | **53.4 ± 4.5** | **0.0073** | **53.3 ± 4.5** | **52.4 ± 5.9** | **100.0** |
| Feedforward Transformer | 1,027,330 | 0.00* | 31.9 ± 4.0 | 31.9 ± 4.0 | 0.0203 | 31.9 ± 4.0† | 28.0 ± 5.3 | — |
| Looped + Noise Reg | 996,874 | 15.22 | 27.9 ± 4.9 | 20.5 ± 1.2 | 0.0359 | 0.0 ± 0.0 | 19.1 ± 2.2 | 28.1 |
| Looped Transformer | 996,874 | 15.22 | 38.5 ± 5.9 | 15.4 ± 8.3 | 0.0540 | 0.1 ± 0.1 | 15.7 ± 8.8 | 16.7 |
| EBR (+ Isotropic Contrastive) | 879,669 | 20.02 | 15.6 ± 3.0 | 10.5 ± 2.2 | 0.1480 | 12.5 ± 2.7 | 6.4 ± 1.3 | 100.0 |
| EBR (+ Contr., Undamped) | 879,669 | 20.02 | 12.2 ± 3.6 | 10.1 ± 1.0 | 0.1564 | 13.8 ± 2.5 | 6.4 ± 1.2 | 92.2 |
| EBR (+ Contr., No Hopfield) | 849,283 | 19.84 | 14.4 ± 1.0 | 9.5 ± 1.0 | 0.1594 | 11.7 ± 0.5 | 5.1 ± 0.4 | 100.0 |

<sub>*Single-pass 15.93 MFLOPs total. †Feedforward has no iterative state to perturb at L=8. Paired t-tests (EBR vs. Looped): L=24 stability +37.9 pp (p = 0.0195, d = 4.07); σ=0.50 kick recovery +53.3 pp (p = 0.0024, d = 11.80); OOD 10-block +36.7 pp (p = 0.0219, d = 3.84).</sub>

---

## Key Figures

### 1. OOD Reasoning Depth Extrapolation (`L = 1..24`, Trained at `L = 6`)
![OOD Reasoning Depth Extrapolation](figures/fig1_depth_extrapolation.png)

### 2. Perturbation Recovery Under Mid-Reasoning Kicks (`t = 8`)
![Perturbation Recovery](figures/fig2_perturbation_recovery.png)

### 3. Learned Hopfield/EBR Energy Landscape & Monotone Lyapunov Descent
![Learned Energy Landscape and Monotonicity](figures/fig3_energy_landscape_monotonicity.png)

### 4. Compute-Stability Frontier, Zero-Shot 10-Block Scaling & Ablations
![Compute Frontier, OOD 10-Block and Ablations](figures/fig4_flops_ood_ablations.png)

---

## Interactive Three.js 3D Arena & Research Blog

The `blog/` directory contains a **Vercel-ready Vite + React + Tailwind + Three.js** interactive research blog featuring:
- **Split-view 3D Topographic Energy Basin + Dual 3D Rigid-Body Block Tower Arena** driven 100% by real test-set rollouts and the true evaluated 32×32 learned energy surface `E_θ(x, y)`.
- Interactive **Inject Perturbation (t=8, σ=0.50)** toggle, **Reasoning Step Scrubber (`L = 0..24`)**, 5 diverse test-set towers (including zero-shot 10-block OOD), Recharts trajectory explorer, and sortable benchmark table.

```bash
cd blog && npm install && npm run dev
```

---

## Repository Structure

```
.
├── modal_run.py                # Parallel 3-seed Modal A10G GPU experiment runner
├── src/
│   ├── physics.py              # Exact 3D oriented support-polygon statics & convex QP projection
│   ├── datasets.py             # 14,200-tower physics-verified 3D equilibrium dataset generator
│   ├── models.py               # Parameter-matched FF-Transformer, Looped Transformer & EBR-Hopfield
│   ├── metrics.py              # Stability, torque, monotonicity, FLOPs & paired statistical tests
│   ├── experiment.py           # Training, OOD depth, perturbation sweeps & Three.js showcase export
│   └── make_figures.py         # Publication-quality 300 DPI PNG + SVG figure generator
├── results/                    # Raw executed JSON & CSV data from 3-seed Modal A10G runs
├── figures/                    # 4 publication-grade figures (PNG + SVG)
├── paper/
│   ├── main.tex                # Complete 8-page LaTeX academic paper
│   ├── references.bib          # Verified BibTeX bibliography
│   └── main.pdf                # Compiled PDF
├── blog/                       # Vercel-ready interactive Three.js + React research blog
└── vercel.json                 # Root Vercel deployment config
```

## Reproducing the Experiment

```bash
# 1. Run full 3-seed experiment on Modal A10G GPUs (writes results/*.json and results/summary_table.csv)
modal run modal_run.py

# 2. Regenerate publication figures (figures/*.{png,svg} and blog/public/figures/)
python3 src/make_figures.py

# 3. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 4. Build interactive Three.js blog
cd blog && npm install && npm run build
```
