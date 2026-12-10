"""
Modal GPU parallel runner for the 3D Physical Equilibrium EBR vs Looped Transformer experiment.

Usage:
  modal run modal_run.py

Fans out all 3 independent seeds [42, 137, 2025] in parallel across 3 Modal A10G GPUs,
aggregates statistics & paired t-tests, and writes all raw artifacts into local results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("ebr-vs-looped-landscapes")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "numpy>=1.26.0",
        "scipy>=1.11.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, gpu="A10G", timeout=1500)
def run_seed_gpu(seed: int, export_showcase: bool) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_single_seed

    return run_single_seed(seed=seed, export_showcase=export_showcase, epochs=45, batch_size=256)


@app.function(image=image, timeout=300)
def aggregate_remote(seed_outputs: list[dict]) -> dict[str, str]:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import aggregate_and_save_results

    aggregate_and_save_results(seed_outputs, output_dir="/tmp/results")
    out_files = {}
    for fname in ("experiment_results.json", "threejs_showcase.json", "summary_table.csv"):
        out_files[fname] = Path(f"/tmp/results/{fname}").read_text()
    return out_files


@app.local_entrypoint()
def main() -> None:
    seeds = [42, 137, 2025]
    export_flags = [True, False, False]
    print(f"Launching {len(seeds)} seeds in PARALLEL on Modal A10G GPUs: {seeds}...", flush=True)
    seed_outputs = list(run_seed_gpu.starmap(zip(seeds, export_flags)))
    print("All 3 GPU seeds completed! Aggregating results...", flush=True)

    files = aggregate_remote.remote(seed_outputs)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (out_dir / fname).write_text(content)
        print(f"Saved results/{fname} ({len(content):,} bytes)")

    res = json.loads(files["experiment_results.json"])
    print("\n=== HEADLINE SUMMARY (3-Seed Mean ± Std) ===")
    for name, s in res["summary"].items():
        print(
            f"{name:20s} | params={s['params']:,} | "
            f"L=6: {s['stab_L6']['mean']*100:5.1f}±{s['stab_L6']['std']*100:4.1f}% | "
            f"L=24: {s['stab_L24']['mean']*100:5.1f}±{s['stab_L24']['std']*100:4.1f}% | "
            f"Kick0.5@24: {s['kick_0.50_L24']['mean']*100:5.1f}±{s['kick_0.50_L24']['std']*100:4.1f}% | "
            f"OOD10@24: {s['ood10_L24']['mean']*100:5.1f}±{s['ood10_L24']['std']*100:4.1f}%"
        )
