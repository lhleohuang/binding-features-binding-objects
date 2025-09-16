#!/usr/bin/env python3
"""
Aggregate (1) Probe3 binding scores and (2) CE loss differences (Probe4 - Probe3)
across multiple seeded runs.

Reads:
  • Binding scores: {plots_root}/seed_*/binding_scores.json
  • Final CE losses: {probes_root}/seed_*/layer_*/train_log.json
    (expects keys 'pair3_union_init' and 'pair4_proj_features', using the last entry's 'loss')

Outputs:
  • plots/aggregate/binding_pair3_mean_std.csv
  • plots/aggregate/binding_pair3_aggregate.json
  • plots/aggregate/binding_pair3_mean_std.png   (mean ± std band)
  • plots/aggregate/loss_diff_mean_std.csv        (Probe4-Probe3)
  • plots/aggregate/loss_diff_mean_std.json
  • plots/aggregate/loss_diff_mean_std.png        (mean ± std band)

Usage:
  python aggregate_binding_scores.py \
      --plots_root plots \
      --probes_root probes \
      --seed_glob "seed_*" \
      --out_dir plots/aggregate \
      --title_binding "Probe3 Binding Score (mean ± std across runs)" \
      --title_loss    "CE Loss Diff (P4 - P3) (mean ± std across runs)"
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt


# ---------------- I/O helpers ----------------

def load_binding_one(json_path: Path) -> Dict[int, float]:
    """Load one run's binding_scores.json → {layer: binding_pair3}."""
    with open(json_path, "r") as f:
        data = json.load(f)
    by_layer: Dict[int, float] = {}
    for row in data:
        L = int(row["layer"])
        if "binding_pair3" in row:
            by_layer[L] = float(row["binding_pair3"])
    return by_layer


def load_lossdiff_one(probes_seed_dir: Path) -> Dict[int, float]:
    """
    Load one run's final CE loss difference per layer:
      diff = loss4 - loss3
    from {probes_seed_dir}/layer_*/train_log.json.
    """
    out: Dict[int, float] = {}
    layer_dirs = sorted([p for p in probes_seed_dir.iterdir()
                         if p.is_dir() and p.name.startswith("layer_")])
    for ld in layer_dirs:
        log_path = ld / "train_log.json"
        if not log_path.exists():
            continue
        try:
            with open(log_path, "r") as f:
                logs = json.load(f)
            loss3 = float(logs["pair3_union_init"][-1]["loss"])
            loss4 = float(logs["pair4_proj_features"][-1]["loss"])
            diff = loss4 - loss3
            # parse layer index from 'layer_XX'
            try:
                idx = int(ld.name.split("_")[1])
            except Exception:
                continue
            out[idx] = diff
        except Exception:
            # If any unexpected structure, skip this layer
            continue
    return out


def stack_runs(runs: List[Dict[int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stack dicts {layer: value} across runs; keep only layers present in ALL runs.
    Returns:
      layers_sorted: [L1, L2, ...]
      X: array shape [num_runs, num_layers]
    """
    if not runs:
        raise ValueError("No runs loaded.")
    common_layers = set(runs[0].keys())
    for r in runs[1:]:
        common_layers &= set(r.keys())
    if not common_layers:
        raise ValueError("No common layers across runs.")
    layers_sorted = np.array(sorted(common_layers), dtype=int)
    X = np.array([[r[L] for L in layers_sorted] for r in runs], dtype=float)
    return layers_sorted, X


# ---------------- Main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots_root", type=str, default="plots",
                    help="Root dir containing plots/seed_*/binding_scores.json")
    ap.add_argument("--probes_root", type=str, default="probes",
                    help="Root dir containing probes/seed_*/layer_*/train_log.json")
    ap.add_argument("--seed_glob", type=str, default="seed_*",
                    help="Glob under roots to find per-seed subfolders.")
    ap.add_argument("--out_dir", type=str, default="plots/aggregate",
                    help="Directory to save aggregate CSV/JSON/PNGs.")
    ap.add_argument("--title_binding", type=str,
                    default="Probe3 Binding Score (mean ± std across runs)")
    ap.add_argument("--title_loss", type=str,
                    default="CE Loss Diff (P4 - P3) (mean ± std across runs)")
    args = ap.parse_args()

    plots_root = Path(args.plots_root)
    probes_root = Path(args.probes_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather seed dirs from plots_root (authoritative list of completed runs)
    seed_dirs = sorted([p for p in plots_root.glob(args.seed_glob) if p.is_dir()])
    if not seed_dirs:
        raise FileNotFoundError(f"No seed directories matching '{args.seed_glob}' found under {plots_root}")

    # ---------- Binding (Probe3) ----------
    binding_runs: List[Dict[int, float]] = []
    for sd in seed_dirs:
        js = sd / "binding_scores.json"
        if not js.exists():
            print(f"[warn] Missing {js}; skipping binding for this seed.")
            continue
        binding_runs.append(load_binding_one(js))
    if not binding_runs:
        raise FileNotFoundError("No binding_scores.json files found for Probe3 aggregation.")
    layers_b, X_b = stack_runs(binding_runs)
    mu_b = X_b.mean(axis=0)
    sd_b = X_b.std(axis=0, ddof=1) if X_b.shape[0] > 1 else np.zeros_like(mu_b)

    # Save Probe3 binding CSV/JSON
    csv_b = out_dir / "binding_pair3_mean_std.csv"
    with open(csv_b, "w") as f:
        f.write("layer,mean,std,N\n")
        for L, m, s in zip(layers_b, mu_b, sd_b):
            f.write(f"{int(L)},{m:.8f},{s:.8f},{X_b.shape[0]}\n")
    with open(out_dir / "binding_pair3_aggregate.json", "w") as f:
        json.dump({
            "layers": layers_b.tolist(),
            "mean": mu_b.tolist(),
            "std": sd_b.tolist(),
            "N": int(X_b.shape[0]),
        }, f, indent=2)

    # Plot Probe3 binding mean ± std
    plt.figure(figsize=(8.5, 4.8))
    line_b, = plt.plot(layers_b, mu_b, marker="o", label="Probe3 vs Union")
    c_b = line_b.get_color()
    plt.fill_between(layers_b, mu_b - sd_b, mu_b + sd_b, alpha=0.2, color=c_b, label="±1σ")
    plt.xlabel("Layer")
    plt.ylabel("Binding score")
    plt.title(args.title_binding)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    png_b = out_dir / "binding_pair3_mean_std.png"
    plt.savefig(png_b, dpi=150)
    print(f"Saved: {csv_b}\nSaved: {png_b}")

    # ---------- CE loss diff (Probe4 - Probe3) ----------
    loss_runs: List[Dict[int, float]] = []
    for sd in seed_dirs:
        seed_name = sd.name  # e.g., "seed_1337"
        probes_seed_dir = probes_root / seed_name
        if not probes_seed_dir.exists():
            print(f"[warn] Missing probes dir {probes_seed_dir}; skipping CE loss diff for this seed.")
            continue
        diffs = load_lossdiff_one(probes_seed_dir)
        if diffs:
            loss_runs.append(diffs)
        else:
            print(f"[warn] No loss diffs found in {probes_seed_dir}; skipping.")
    if not loss_runs:
        print("[warn] No CE loss differences aggregated; skipping loss plots.")
        return

    layers_l, X_l = stack_runs(loss_runs)
    mu_l = X_l.mean(axis=0)
    sd_l = X_l.std(axis=0, ddof=1) if X_l.shape[0] > 1 else np.zeros_like(mu_l)

    # Save loss diff CSV/JSON
    csv_l = out_dir / "loss_diff_mean_std.csv"
    with open(csv_l, "w") as f:
        f.write("layer,mean,std,N\n")
        for L, m, s in zip(layers_l, mu_l, sd_l):
            f.write(f"{int(L)},{m:.8f},{s:.8f},{X_l.shape[0]}\n")
    with open(out_dir / "loss_diff_mean_std.json", "w") as f:
        json.dump({
            "layers": layers_l.tolist(),
            "mean": mu_l.tolist(),
            "std": sd_l.tolist(),
            "N": int(X_l.shape[0]),
            "definition": "mean/std over seeds of (Probe4 CE loss - Probe3 CE loss) per layer"
        }, f, indent=2)

    # Plot loss diff mean ± std
    plt.figure(figsize=(8.5, 4.8))
    line_l, = plt.plot(layers_l, mu_l, marker="^", label="CE Loss Diff: P4 - P3")
    c_l = line_l.get_color()
    plt.fill_between(layers_l, mu_l - sd_l, mu_l + sd_l, alpha=0.2, color=c_l, label="±1σ")
    plt.xlabel("Layer")
    plt.ylabel("Cross-entropy loss difference")
    plt.title(args.title_loss)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    png_l = out_dir / "loss_diff_mean_std.png"
    plt.savefig(png_l, dpi=150)
    print(f"Saved: {csv_l}\nSaved: {png_l}")


if __name__ == "__main__":
    main()
