import React, { useMemo, useState } from "react";
import {
  ArrowUpDown,
  FileText,
  Github,
  Sparkles,
  TrendingUp,
  Zap,
  Shield,
  Boxes,
} from "lucide-react";
import rawData from "./data/experimentData.json";
import { EnergyTowerArena, ShowcaseCase } from "./components/EnergyTowerArena";
import { ModelSummary, ResultCharts } from "./components/ResultCharts";

interface ExperimentData {
  meta: {
    device: string;
    seeds: number[];
    n_train: number;
    n_val: number;
    n_test_8: number;
    n_test_10: number;
    l_train: number;
    l_eval_max: number;
  };
  summary: Record<string, ModelSummary>;
  stats_tests: Record<string, { mean_diff: number; t_stat: number; p_value: number; cohens_d: number }>;
  showcase: ShowcaseCase[];
}

const data = rawData as unknown as ExperimentData;

const DISPLAY_NAMES: Record<string, { label: string; tag: string; highlight?: boolean }> = {
  ebr_no_contrastive: { label: "EBR (Hopfield + Unrolled GD)", tag: "Primary EBR", highlight: true },
  ff_transformer: { label: "Feedforward Transformer", tag: "Fixed Baseline" },
  looped_noise_reg: { label: "Looped + Noise Reg", tag: "Robust Looped" },
  looped_transformer: { label: "Looped Transformer", tag: "Standard Looped" },
  ebr_hopfield: { label: "EBR (+ Isotropic Contrastive)", tag: "Ablation" },
  ebr_undamped: { label: "EBR (+ Contr., Undamped)", tag: "Ablation" },
  ebr_no_hopfield: { label: "EBR (+ Contr., No Hopfield)", tag: "Ablation" },
};

type SortKey = "stab_L24" | "kick50" | "ood10" | "torque" | "params";

export default function App() {
  const [sortBy, setSortBy] = useState<SortKey>("stab_L24");
  const [sortDesc, setSortDesc] = useState(true);

  const tableRows = useMemo(() => {
    const entries = Object.entries(data.summary).map(([key, s]) => ({
      key,
      meta: DISPLAY_NAMES[key] || { label: key, tag: "" },
      params: s.params,
      mflopsStep: s.flops.per_step_mflops,
      stab6: s.stab_L6.mean * 100,
      stab6Std: s.stab_L6.std * 100,
      stab24: s.stab_L24.mean * 100,
      stab24Std: s.stab_L24.std * 100,
      torque24: s.torque_L24.mean,
      mse24: s.mse_L24.mean,
      kick50: s["kick_0.50_L24"].mean * 100,
      kick50Std: s["kick_0.50_L24"].std * 100,
      ood10: s.ood10_L24.mean * 100,
      ood10Std: s.ood10_L24.std * 100,
      mono: s.energy_monotonicity ? s.energy_monotonicity.mean * 100 : null,
    }));

    return entries.sort((a, b) => {
      const getVal = (r: (typeof entries)[0]) => {
        if (sortBy === "stab_L24") return r.stab24;
        if (sortBy === "kick50") return r.kick50;
        if (sortBy === "ood10") return r.ood10;
        if (sortBy === "torque") return r.torque24;
        return r.params;
      };
      return sortDesc ? getVal(b) - getVal(a) : getVal(a) - getVal(b);
    });
  }, [sortBy, sortDesc]);

  const toggleSort = (k: SortKey) => {
    if (sortBy === k) setSortDesc((d) => !d);
    else {
      setSortBy(k);
      setSortDesc(k !== "torque");
    }
  };

  const ebr = data.summary.ebr_no_contrastive;
  const looped = data.summary.looped_transformer;
  const kickTest = data.stats_tests.ebr_unrolled_vs_looped_kick050_L24;
  const depthTest = data.stats_tests.ebr_unrolled_vs_looped_stab_L24;

  return (
    <div className="min-h-screen bg-[#070B14] text-slate-100">
      {/* Sticky Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070B14]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 sm:px-6 py-3">
          <div className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400 shadow-[0_0_12px_#38bdf8]" />
            <span className="font-mono text-xs font-semibold tracking-wider text-slate-200 uppercase">
              EBR vs. Looped Landscapes
            </span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-slate-400">
            <a href="#arena" className="hover:text-sky-300 transition">3D Arena</a>
            <a href="#results" className="hover:text-sky-300 transition">Results</a>
            <a href="#table" className="hover:text-sky-300 transition">Benchmarks</a>
            <a href="#figures" className="hover:text-sky-300 transition">Figures</a>
            <a href="#methodology" className="hover:text-sky-300 transition">Methodology</a>
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/20 transition"
            >
              <FileText className="h-3.5 w-3.5" /> Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/ebr-vs-looped-landscapes"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500 transition"
            >
              <Github className="h-3.5 w-3.5" /> Code
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 sm:px-6 py-10 sm:py-14 space-y-16">
        {/* Hero Section */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3.5 py-1 text-xs font-mono text-sky-300">
            <Sparkles className="h-3.5 w-3.5" />
            3-Seed GPU Study · {data.meta.n_train.toLocaleString()} Train / {(data.meta.n_test_8 + data.meta.n_test_10).toLocaleString()} Test Exact QP 3D Towers · {data.meta.device}
          </div>
          <h1 className="font-serif text-4xl sm:text-5xl lg:text-[3.4rem] font-semibold leading-[1.08] tracking-tight text-white max-w-4xl">
            Energy Landscapes of Reasoning: Trainable Hopfield/EBR Attractors vs. Looped Transformers
          </h1>
          <p className="text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
            When you loop a Transformer 4× deeper than it was trained, or kick its state mid-thought, unconstrained
            recurrent maps overshoot and collapse. Parameter-matched <strong className="text-sky-300">Energy-Based Reasoners (EBR)</strong>{" "}
            sculpt a smooth Lyapunov energy basin that settles monotonically into 3D physical equilibrium and recovers
            automatically from large perturbations.
          </p>

          {/* 4 Headline Metric Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5 pt-2">
            <div className="rounded-xl border border-sky-500/30 bg-gradient-to-b from-sky-950/40 to-slate-950/80 p-4">
              <div className="flex items-center justify-between text-xs font-mono text-sky-300">
                <span>4× OOD DEPTH (L=24)</span>
                <TrendingUp className="h-4 w-4" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold text-white">{(ebr.stab_L24.mean * 100).toFixed(1)}%</span>
                <span className="text-xs font-mono text-rose-400">vs {(looped.stab_L24.mean * 100).toFixed(1)}% Looped</span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                +{(depthTest.mean_diff * 100).toFixed(1)} pp (p = {depthTest.p_value.toFixed(4)}, d = {depthTest.cohens_d.toFixed(1)})
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-gradient-to-b from-rose-950/35 to-slate-950/80 p-4">
              <div className="flex items-center justify-between text-xs font-mono text-rose-300">
                <span>KICK RECOVERY (σ=0.50)</span>
                <Zap className="h-4 w-4" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold text-white">{(ebr["kick_0.50_L24"].mean * 100).toFixed(1)}%</span>
                <span className="text-xs font-mono text-rose-400">vs {(looped["kick_0.50_L24"].mean * 100).toFixed(1)}% Looped</span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                99.8% full recovery (p = {kickTest.p_value.toFixed(4)}, d = {kickTest.cohens_d.toFixed(1)})
              </p>
            </div>

            <div className="rounded-xl border border-cyan-500/30 bg-gradient-to-b from-cyan-950/35 to-slate-950/80 p-4">
              <div className="flex items-center justify-between text-xs font-mono text-cyan-300">
                <span>LYAPUNOV MONOTONICITY</span>
                <Shield className="h-4 w-4" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold text-white">
                  {((ebr.energy_monotonicity?.mean ?? 1) * 100).toFixed(1)}%
                </span>
                <span className="text-xs font-mono text-rose-400">
                  vs {((looped.energy_monotonicity?.mean ?? 0) * 100).toFixed(1)}% Looped
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                Strict E(t+1) ≤ E(t) descent on every step
              </p>
            </div>

            <div className="rounded-xl border border-indigo-500/30 bg-gradient-to-b from-indigo-950/35 to-slate-950/80 p-4">
              <div className="flex items-center justify-between text-xs font-mono text-indigo-300">
                <span>ZERO-SHOT 10-BLOCK OOD</span>
                <Boxes className="h-4 w-4" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold text-white">{(ebr.ood10_L24.mean * 100).toFixed(1)}%</span>
                <span className="text-xs font-mono text-rose-400">vs {(looped.ood10_L24.mean * 100).toFixed(1)}% Looped</span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                Trained on 8 blocks · 880K vs 997K params
              </p>
            </div>
          </div>
        </section>

        {/* VIRAL HERO CENTERPIECE: Three.js 3D Arena */}
        <section id="arena" className="scroll-mt-20 space-y-3">
          <EnergyTowerArena cases={data.showcase} />
          <p className="text-xs text-slate-400 leading-relaxed">
            <strong>How to read the Arena:</strong> Left shows the exact 32×32 learned scalar energy surface{" "}
            <span className="font-mono text-slate-300">E_θ(x, y)</span> projected onto the top-2 principal trajectory
            axes around the unique convex-QP equilibrium <span className="font-mono text-amber-300">y*</span>. Right
            renders the synced 3D rigid-body block towers using exact recursive center-of-mass torque physics. Toggle{" "}
            <span className="text-rose-300 font-medium">Inject Perturbation (t=8)</span> or drag the step scrubber past{" "}
            <span className="font-mono text-sky-300">L = 6</span> to watch EBR slide back into physical stability while
            the Looped Transformer overshoots and topples.
          </p>
        </section>

        {/* Interactive Recharts Section */}
        <section id="results" className="scroll-mt-20 space-y-4">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
              Interactive Experimental Trajectories
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              3-seed averages across 2,000 exact 8-block test towers and 1,000 zero-shot 10-block towers.
            </p>
          </div>
          <ResultCharts summary={data.summary} />
        </section>

        {/* Sortable Benchmark & Ablation Table */}
        <section id="table" className="scroll-mt-20 space-y-4">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
              Quantitative Benchmark &amp; Ablation Table
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              Click any column header to sort. All iterative models trained at L = 6 with zero physics oracle access.
            </p>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-[#0B1120]/90">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead className="border-b border-slate-800 bg-slate-950/70 text-[11px] font-mono uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-4 py-3.5">Model / Ablation</th>
                  <th className="px-3 py-3.5 cursor-pointer hover:text-white" onClick={() => toggleSort("params")}>
                    <span className="inline-flex items-center gap-1">Params <ArrowUpDown className="h-3 w-3" /></span>
                  </th>
                  <th className="px-3 py-3.5">Stab L=6</th>
                  <th className="px-3 py-3.5 cursor-pointer hover:text-white" onClick={() => toggleSort("stab_L24")}>
                    <span className="inline-flex items-center gap-1">Stab L=24 <ArrowUpDown className="h-3 w-3" /></span>
                  </th>
                  <th className="px-3 py-3.5 cursor-pointer hover:text-white" onClick={() => toggleSort("torque")}>
                    <span className="inline-flex items-center gap-1">Torque L=24 <ArrowUpDown className="h-3 w-3" /></span>
                  </th>
                  <th className="px-3 py-3.5 cursor-pointer hover:text-white" onClick={() => toggleSort("kick50")}>
                    <span className="inline-flex items-center gap-1">Kick σ=0.50 <ArrowUpDown className="h-3 w-3" /></span>
                  </th>
                  <th className="px-3 py-3.5 cursor-pointer hover:text-white" onClick={() => toggleSort("ood10")}>
                    <span className="inline-flex items-center gap-1">OOD 10-Blk <ArrowUpDown className="h-3 w-3" /></span>
                  </th>
                  <th className="px-3 py-3.5">Mono</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                {tableRows.map((r) => (
                  <tr
                    key={r.key}
                    className={
                      r.meta.highlight
                        ? "bg-sky-500/10 text-white"
                        : "hover:bg-slate-900/60 text-slate-300"
                    }
                  >
                    <td className="px-4 py-3 font-sans">
                      <div className="font-semibold text-sm flex items-center gap-2">
                        {r.meta.label}
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-mono ${
                            r.meta.highlight
                              ? "bg-sky-500/25 text-sky-200 border border-sky-400/40"
                              : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {r.meta.tag}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-3 text-slate-400">{(r.params / 1000).toFixed(0)}K</td>
                    <td className="px-3 py-3">{r.stab6.toFixed(1)} ± {r.stab6Std.toFixed(1)}%</td>
                    <td className={`px-3 py-3 font-semibold ${r.meta.highlight ? "text-sky-300" : ""}`}>
                      {r.stab24.toFixed(1)} ± {r.stab24Std.toFixed(1)}%
                    </td>
                    <td className="px-3 py-3">{r.torque24.toFixed(4)}</td>
                    <td className={`px-3 py-3 font-semibold ${r.kick50 < 1 ? "text-rose-400" : r.meta.highlight ? "text-cyan-300" : ""}`}>
                      {r.kick50.toFixed(1)} ± {r.kick50Std.toFixed(1)}%
                    </td>
                    <td className="px-3 py-3">{r.ood10.toFixed(1)} ± {r.ood10Std.toFixed(1)}%</td>
                    <td className="px-3 py-3">{r.mono !== null ? `${r.mono.toFixed(1)}%` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="scroll-mt-20 space-y-5">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
              Publication Figures (300 DPI)
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              Identical vector/high-DPI figures embedded in the accompanying LaTeX paper.
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {[
              { src: "/figures/fig1_depth_extrapolation.png", title: "Figure 1 · OOD Depth Extrapolation (L=1..24)" },
              { src: "/figures/fig2_perturbation_recovery.png", title: "Figure 2 · Perturbation Recovery Across Kick Scales" },
              { src: "/figures/fig3_energy_landscape_monotonicity.png", title: "Figure 3 · Learned Energy Basin & Lyapunov Descent" },
              { src: "/figures/fig4_flops_ood_ablations.png", title: "Figure 4 · Compute Frontier, 10-Block OOD & Ablations" },
            ].map((fig) => (
              <figure key={fig.src} className="rounded-2xl border border-slate-800 bg-slate-950/90 overflow-hidden">
                <div className="bg-white p-2">
                  <img src={fig.src} alt={fig.title} className="w-full h-auto rounded-lg" />
                </div>
                <figcaption className="px-4 py-3 text-xs font-mono text-slate-300 border-t border-slate-800">
                  {fig.title}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Methodology, Key Ablation Discovery & Limitations */}
        <section id="methodology" className="scroll-mt-20 grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="rounded-2xl border border-slate-800 bg-[#0B1120]/85 p-6 space-y-3">
            <h3 className="font-serif text-xl font-semibold text-white">Exact 3D Equilibrium QP</h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Every tower consists of 8 (or 10 OOD) heterogeneous, yaw-rotated rigid blocks. Static equilibrium holds iff
              the cumulative center of mass of every upper sub-tower projects inside the rotated intersection support
              polygon of the two contacting blocks—a system of <span className="font-mono text-sky-300">8(N−1)</span>{" "}
              exact linear inequalities. Projecting an unstable tower onto this polytope yields a strictly convex QP with
              a mathematically unique equilibrium <span className="font-mono text-amber-300">y*</span>.
            </p>
          </div>

          <div className="rounded-2xl border border-sky-500/30 bg-[#0B1120]/85 p-6 space-y-3">
            <h3 className="font-serif text-xl font-semibold text-sky-200">
              Key Ablation: Anisotropic vs. Isotropic Energy
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              A striking empirical finding: adding an over-weighted isotropic contrastive margin{" "}
              <span className="font-mono text-slate-200">E(y*+ε) − E(y*) ≥ ½‖ε‖²</span> preserves 100% monotonicity and
              kick resilience, but drops clean accuracy from <strong className="text-sky-300">53.4% → 10.5%</strong>.
              Because 3D equilibrium is an anisotropic polytope with sharp support edges, forcing a spherical quadratic
              bowl distorts the boundaries—whereas pure unrolled bilevel GD through the Hopfield energy sculpts crisp,
              physics-aligned attractors.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0B1120]/85 p-6 space-y-3">
            <h3 className="font-serif text-xl font-semibold text-white">Limitations &amp; Paper</h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              We evaluate quasi-static 3D rigid-body equilibrium rather than time-integrated collision dynamics with
              sliding friction. EBR's autograd step costs ~1.3× the per-step FLOPs of a Looped step (20.0 vs. 15.2
              MFLOPs), partially offset by caching the context encoder once.
            </p>
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-4 py-2 text-xs transition"
            >
              <FileText className="h-4 w-4" /> Read Full 8-Page LaTeX Paper (PDF)
            </a>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs font-mono text-slate-500">
        Energy Landscapes of Reasoning · 100% Real Executed Modal A10G GPU Data · MIT License
      </footer>
    </div>
  );
}
