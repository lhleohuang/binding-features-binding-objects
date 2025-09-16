#!/usr/bin/env python3
"""
Compute binding scores between learned pair-probe subspaces and the
(color ∪ shape) union subspace, per transformer layer, and plot results.

Definition (from screenshot):
  Let U_∪S and V_S be orthonormal bases for H_∪S and H_S, respectively.
  Set M_S = U_∪S^T V_S. The singular values of M_S are the cosines of the
  principal angles between the two subspaces. The binding score is

      B_S = 1 - (1 / r_S) * sum_{i=1}^q (σ_i)^2

  where r_S = rank(H_S) = dim(V_S), and q = min(rank(H_∪S), r_S).

This script:
  • Loads probe weights saved by train_probes.py per layer.
  • Forms orthonormal bases for color, shape, their union, and the pair probes.
  • Computes two binding scores per layer:
       a) pair3 vs union  (probe3: trained on original features; union-initialized)
       b) pair4 vs union  (probe4: trained on features projected to union)
  • Saves a CSV/JSON of scores and a PNG line plot.

Usage:
  python binding_score.py \
    --probes_dir probes_dino_b16 \
    --out_dir binding_scores

Outputs in out_dir:
  - binding_scores.csv (layer, score_pair3, score_pair4, ranks)
  - binding_scores.json
  - binding_scores.png (line plot)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

# --------------------- Linear algebra helpers ---------------------

def svd_basis_from_weights(W: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Return orthonormal basis U ∈ R^{C×r} for row-space of W (W ∈ R^{K×C}).
    Uses SVD of W^T = U S V^T and keeps columns of U with singular values > tol.
    """
    WT = W.T  # [C, K]
    if WT.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    U, S, Vt = np.linalg.svd(WT, full_matrices=False)
    r = int((S > tol).sum()) if S.size else 0
    return U[:, :r] if r > 0 else U[:, :0]


def union_basis(Uc: np.ndarray, Us: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if Uc.size == 0 and Us.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    M = Uc if Us.size == 0 else (Us if Uc.size == 0 else np.concatenate([Uc, Us], axis=1))
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    r = int((S > tol).sum()) if S.size else 0
    return U[:, :r] if r > 0 else U[:, :0]


def binding_score(U_union: np.ndarray, V_probe: np.ndarray) -> float:
    """Compute B_S = 1 - (1/r_S) * sum_{i=1}^q σ_i^2, where σ are singular values of M=U^T V.
    Returns NaN if r_S == 0.
    """
    r_u = U_union.shape[1]
    r_s = V_probe.shape[1]
    if r_s == 0:
        return float('nan')
    if r_u == 0:
        # union space empty ⇒ σ_i = 0 ⇒ score = 1 - 0 = 1
        return 1.0
    
    M = U_union.T @ V_probe  # [r_u, r_s]
    # singular values (cosines of principal angles)
    s = np.linalg.svd(M, compute_uv=False)
    q = min(r_u, r_s)
    s2_sum = float(np.sum((s[:q]) ** 2))
    return 1.0 - s2_sum / r_s

# --------------------- I/O helpers ---------------------

def load_npz(path: Path, keys=('W',)) -> Dict[str, np.ndarray]:
    arrs: Dict[str, np.ndarray] = {}
    with np.load(path) as z:
        for k in keys:
            if k in z:
                arrs[k] = z[k]
            else:
                raise KeyError(f"Missing key '{k}' in {path}")
    return arrs


def find_saved(dir_path: Path, stem: str) -> Path:
    final = dir_path / f"{stem}.npz"
    if final.exists():
        return final
    raise FileNotFoundError(f"{final} not found")

# --------------------- Main logic ---------------------

def process_layer(layer_dir: Path) -> Optional[Dict]:
    """Return dict with scores and ranks for one layer directory."""
    # Load color/shape weights → bases
    color_p = find_saved(layer_dir, 'color_probe')
    shape_p = find_saved(layer_dir, 'shape_probe')
    pair3_p = find_saved(layer_dir, 'pair_probe3_union_init')
    pair4_p = find_saved(layer_dir, 'pair_probe4_proj_features')

    Wc = load_npz(color_p)['W']
    Ws = load_npz(shape_p)['W']
    W3 = load_npz(pair3_p)['W']
    W4 = load_npz(pair4_p)['W']

    Uc = svd_basis_from_weights(Wc)
    Us = svd_basis_from_weights(Ws)
    Uu = union_basis(Uc, Us)

    U3 = svd_basis_from_weights(W3)
    U4 = svd_basis_from_weights(W4)

    bs3 = binding_score(Uu, U3)
    bs4 = binding_score(Uu, U4)

    return {
        'rank_color': int(Uc.shape[1]),
        'rank_shape': int(Us.shape[1]),
        'rank_union': int(Uu.shape[1]),
        'rank_pair3': int(U3.shape[1]),
        'rank_pair4': int(U4.shape[1]),
        'binding_pair3': float(bs3),
        'binding_pair4': float(bs4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes_dir', type=str, default="probes",
                    help='Root dir with per-layer subfolders from train_probes.py')
    ap.add_argument('--out_dir', type=str, default="plots",
                    help='Where to save binding score table and plot')
    ap.add_argument('--title', type=str, default='Binding Score per Layer')
    args = ap.parse_args()

    probes_dir = Path(args.probes_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_dirs = sorted([p for p in probes_dir.iterdir() if p.is_dir() and p.name.startswith('layer_')])
    if not layer_dirs:
        raise FileNotFoundError(f"No layer_* directories found in {probes_dir}")

    layers = []
    s3 = []
    s4 = []
    ranks = []

    loss3 = []  # final test_loss for pair3
    loss4 = []  # final test_loss for pair4

    for ld in layer_dirs:
        res = process_layer(ld)
        if res is None:
            continue

        log_path = ld / 'train_log.json'
        with open(log_path, 'r') as f:
            logs = json.load(f)
        pair3_log = logs['pair3_union_init'][-1]
        pair4_log = logs['pair4_proj_features'][-1]
        loss3.append(float(pair3_log['loss']))
        loss4.append(float(pair4_log['loss']))

        # parse index from name like layer_00
        try:
            idx = int(ld.name.split('_')[1])
        except Exception:
            idx = len(layers)
        layers.append(idx)
        s3.append(res['binding_pair3'])
        s4.append(res['binding_pair4'])
        ranks.append(res)

    # Sort by layer index in case
    order = np.argsort(layers)
    layers = np.array(layers)[order]
    s3 = np.array(s3, dtype=float)[order]
    s4 = np.array(s4, dtype=float)[order]

    loss3 = np.array(loss3, dtype=float)[order]
    loss4 = np.array(loss4, dtype=float)[order]
    loss_diff = loss4 - loss3

    # Save CSV
    csv_path = out_dir / 'binding_scores.csv'
    with open(csv_path, 'w') as f:
        f.write('layer,binding_pair3,binding_pair4\n')
        for L, a, b in zip(layers, s3, s4):
            f.write(f"{int(L)},{a:.6f},{b:.6f}\n")

    # Save JSON with ranks too
    json_path = out_dir / 'binding_scores.json'
    table = []
    for i, L in enumerate(layers):
        row = {
            'layer': int(L),
            'binding_pair3': float(s3[i]),
            'binding_pair4': float(s4[i]),
        }
        row.update({k: v for k, v in ranks[i].items()})
        table.append(row)
    with open(json_path, 'w') as f:
        json.dump(table, f, indent=2)

    # Plot
    plt.figure(figsize=(8, 4.5))
    plt.plot(layers, s3, marker='o', label='Probe3 vs Union')
    # plt.plot(layers, s4, marker='s', label='Probe4 vs Union (baseline)')
    plt.xlabel('Layer')
    plt.ylabel('Binding score')
    plt.title(args.title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    png_path = out_dir / 'binding_scores.png'
    plt.savefig(png_path, dpi=150)
    print(f"Saved: {csv_path}\nSaved: {json_path}\nSaved: {png_path}")

    plt.figure(figsize=(8, 4.5))
    plt.plot(layers, loss3, marker='o', label='Probe3 test loss (final)')
    plt.plot(layers, loss4, marker='s', label='Probe4 test loss (final)')
    plt.plot(layers, loss_diff, marker='^', linestyle='--', label='Loss diff (P4 - P3)')
    plt.xlabel('Layer')
    plt.ylabel('Cross-entropy loss')
    plt.title('Final Test Loss per Layer (and Difference)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    loss_png_path = out_dir / 'binding_losses.png'
    plt.savefig(loss_png_path, dpi=150)
    print(f"Saved: {loss_png_path}")

if __name__ == '__main__':
    main()
