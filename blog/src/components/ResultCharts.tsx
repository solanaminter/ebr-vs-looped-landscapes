import React, { useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
  BarChart,
  Bar,
} from "recharts";

export interface ModelSummary {
  params: number;
  flops: { one_time_mflops: number; per_step_mflops: number };
  stab_L6: { mean: number; std: number };
  stab_L12: { mean: number; std: number };
  stab_L24: { mean: number; std: number };
  mse_L6: { mean: number; std: number };
  mse_L24: { mean: number; std: number };
  torque_L24: { mean: number; std: number };
  kick_0_25_L24?: { mean: number; std: number };
  "kick_0.25_L24": { mean: number; std: number };
  "kick_0.50_L24": { mean: number; std: number };
  "kick_0.75_L24": { mean: number; std: number };
  ood10_L6: { mean: number; std: number };
  ood10_L24: { mean: number; std: number };
  energy_monotonicity: { mean: number; std: number } | null;
  curves_clean_8: {
    stability: { mean: number[]; std: number[] };
    torque: { mean: number[]; std: number[] };
    mse: { mean: number[]; std: number[] };
    step_norm: { mean: number[]; std: number[] };
    energy: { mean: number[]; std: number[] } | null;
  };
  curves_ood_10: {
    stability: { mean: number[]; std: number[] };
    torque: { mean: number[]; std: number[] };
    mse: { mean: number[]; std: number[] };
  };
  curves_kick_0_50?: unknown;
  "curves_kick_0.50": {
    stability: { mean: number[]; std: number[] };
    torque: { mean: number[]; std: number[] };
    mse: { mean: number[]; std: number[] };
    energy: { mean: number[]; std: number[] } | null;
  };
}

interface Props {
  summary: Record<string, ModelSummary>;
}

const MODEL_SERIES = [
  { key: "ebr_no_contrastive", name: "EBR (Hopfield + Unrolled GD)", color: "#38BDF8" },
  { key: "looped_transformer", name: "Looped Transformer", color: "#FB7185" },
  { key: "looped_noise_reg", name: "Looped + Noise Reg", color: "#F59E0B" },
  { key: "ff_transformer", name: "Feedforward Transformer", color: "#94A3B8" },
  { key: "ebr_hopfield", name: "EBR (+ Isotropic Contrastive)", color: "#818CF8" },
];

export const ResultCharts: React.FC<Props> = ({ summary }) => {
  const [tab, setTab] = useState<"depth" | "kick" | "ood10" | "energy">("depth");

  const buildStepData = (mode: "depth" | "kick" | "ood10" | "energy") => {
    const rows = [];
    for (let t = 0; t <= 24; t++) {
      const row: Record<string, number> = { step: t };
      for (const s of MODEL_SERIES) {
        const m = summary[s.key];
        if (!m) continue;
        if (mode === "depth") {
          row[s.key] = +(m.curves_clean_8.stability.mean[t] * 100).toFixed(2);
        } else if (mode === "kick") {
          row[s.key] = +(m["curves_kick_0.50"].stability.mean[t] * 100).toFixed(2);
        } else if (mode === "ood10") {
          row[s.key] = +(m.curves_ood_10.stability.mean[t] * 100).toFixed(2);
        } else if (mode === "energy") {
          if (m.curves_clean_8.energy) {
            row[s.key] = +m.curves_clean_8.energy.mean[t].toFixed(4);
          }
        }
      }
      rows.push(row);
    }
    return rows;
  };

  const kickBarData = [
    {
      sigma: "Clean (σ=0)",
      ebr: +(summary.ebr_no_contrastive.stab_L24.mean * 100).toFixed(1),
      ebr_iso: +(summary.ebr_hopfield.stab_L24.mean * 100).toFixed(1),
      looped_nr: +(summary.looped_noise_reg.stab_L24.mean * 100).toFixed(1),
      looped: +(summary.looped_transformer.stab_L24.mean * 100).toFixed(1),
    },
    {
      sigma: "σ = 0.25",
      ebr: +(summary.ebr_no_contrastive["kick_0.25_L24"].mean * 100).toFixed(1),
      ebr_iso: +(summary.ebr_hopfield["kick_0.25_L24"].mean * 100).toFixed(1),
      looped_nr: +(summary.looped_noise_reg["kick_0.25_L24"].mean * 100).toFixed(1),
      looped: +(summary.looped_transformer["kick_0.25_L24"].mean * 100).toFixed(1),
    },
    {
      sigma: "σ = 0.50",
      ebr: +(summary.ebr_no_contrastive["kick_0.50_L24"].mean * 100).toFixed(1),
      ebr_iso: +(summary.ebr_hopfield["kick_0.50_L24"].mean * 100).toFixed(1),
      looped_nr: +(summary.looped_noise_reg["kick_0.50_L24"].mean * 100).toFixed(1),
      looped: +(summary.looped_transformer["kick_0.50_L24"].mean * 100).toFixed(1),
    },
    {
      sigma: "σ = 0.75",
      ebr: +(summary.ebr_no_contrastive["kick_0.75_L24"].mean * 100).toFixed(1),
      ebr_iso: +(summary.ebr_hopfield["kick_0.75_L24"].mean * 100).toFixed(1),
      looped_nr: +(summary.looped_noise_reg["kick_0.75_L24"].mean * 100).toFixed(1),
      looped: +(summary.looped_transformer["kick_0.75_L24"].mean * 100).toFixed(1),
    },
  ];

  const data = buildStepData(tab);

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-800 bg-[#0B1120]/85 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              Interactive Trajectory Explorer (3-Seed Mean)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Hover any reasoning step L = 0..24 to inspect exact physical stability or learned Lyapunov energy.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["depth", "OOD Depth (L=1..24)"],
                ["kick", "Kick Recovery (σ=0.50)"],
                ["ood10", "Zero-Shot 10-Block"],
                ["energy", "Learned Energy E(x, y)"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  tab === id
                    ? "bg-sky-500/20 text-sky-200 border border-sky-400/50"
                    : "bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[340px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
              <XAxis
                dataKey="step"
                stroke="#94A3B8"
                fontSize={12}
                label={{ value: "Reasoning Steps (L)", position: "insideBottom", offset: -4, fill: "#94A3B8", fontSize: 12 }}
              />
              <YAxis
                stroke="#94A3B8"
                fontSize={12}
                domain={tab === "energy" ? ["auto", "auto"] : [0, 100]}
                unit={tab === "energy" ? "" : "%"}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0F172A",
                  border: "1px solid #334155",
                  borderRadius: "10px",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
              <ReferenceLine
                x={6}
                stroke="#64748B"
                strokeDasharray="4 4"
                label={{ value: "Train L=6", fill: "#94A3B8", fontSize: 11, position: "top" }}
              />
              {tab === "kick" && (
                <ReferenceLine
                  x={8}
                  stroke="#EF4444"
                  strokeDasharray="4 4"
                  label={{ value: "Kick t=8", fill: "#FCA5A5", fontSize: 11, position: "top" }}
                />
              )}
              {MODEL_SERIES.filter((s) => !(tab === "energy" && s.key === "ff_transformer")).map((s) => (
                <Line
                  key={s.key}
                  type="monotone"
                  dataKey={s.key}
                  name={s.name}
                  stroke={s.color}
                  strokeWidth={s.key === "ebr_hopfield" || s.key === "looped_transformer" ? 2.6 : 1.7}
                  dot={false}
                  strokeDasharray={s.key === "ff_transformer" ? "5 5" : undefined}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Kick Magnitude Bar Chart */}
      <div className="rounded-2xl border border-slate-800 bg-[#0B1120]/85 p-5">
        <h3 className="text-base font-semibold text-slate-100 mb-1">
          Perturbation Resilience Across Kick Scales (Final Stability at L = 24)
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          Exact physical stability (%) after injecting a Gaussian displacement kick at L = 8 and allowing 16 recovery steps.
        </p>
        <div className="h-[280px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={kickBarData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
              <XAxis dataKey="sigma" stroke="#94A3B8" fontSize={12} />
              <YAxis stroke="#94A3B8" fontSize={12} domain={[0, 100]} unit="%" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0F172A",
                  border: "1px solid #334155",
                  borderRadius: "10px",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Bar dataKey="ebr" name="EBR (Hopfield + Unrolled)" fill="#38BDF8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ebr_iso" name="EBR (+ Isotropic Contrastive)" fill="#818CF8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="looped_nr" name="Looped + Noise Reg" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              <Bar dataKey="looped" name="Looped Transformer" fill="#FB7185" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
