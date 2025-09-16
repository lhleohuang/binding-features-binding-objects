"""
Train linear probes (SGD only) on ViT patch activations saved by generate_activations.py.

Changes in this version:
  - Uses an ORTHOGONAL PROJECTOR P = U U^T built from the union basis U for:
      (3) initializing weights entirely within the union subspace: W0 := Wrand @ P
      (4) projecting features: X' := X @ P   (keeps C-dim, confines to union)
  - tqdm shows epoch stats in the bar (train acc, test acc, loss). No separate prints.

Probes per layer:
  1) Color probe (5-way)
  2) Shape probe (5-way)
  3) Pair probe (10-way), weights INIT constrained to the union subspace (projector init)
  4) Pair probe (10-way), FEATURES first projected with the union projector, then trained

Key requirements:
  - Optimizer: SGD (no momentum), no weight decay, no dropout/BN/std.
  - Defaults: batch_size=2048, lr=1e-2, epochs=20 (configurable).
  - Train/test split with NO SHUFFLING.
  - Color/shape subspaces via SVD on weights; union via SVD of concatenated bases.
  - Artifacts per layer in OUT_DIR/layer_XX/: weights, bases, projector, logs.

Example:
  python train_probes.py \
      --acts_dir activations_dino_b16 \
      --out_dir probes_dino_b16 \
      --epochs 20 --lr 1e-2 --batch_size 2048

Expected inputs (per layer_XX.npz from generate_activations.py):
  X:        [N_objects, C]
  y_color:  [N_objects, 5]   (one-hot)
  y_shape:  [N_objects, 5]   (one-hot)
  y_pair:   [N_objects, 10]  (one-hot)
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# --------------------------- Utils ---------------------------

def set_seed(seed: int = 1337):
    torch.manual_seed(seed)
    np.random.seed(seed)

def to_indices_from_onehot(Y_oh: np.ndarray) -> np.ndarray:
    if Y_oh.ndim != 2:
        raise ValueError("One-hot array must be 2D")
    return np.argmax(Y_oh, axis=1).astype(np.int64)

def split_train_test_no_shuffle(
    X: np.ndarray, y: np.ndarray, split: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = X.shape[0]
    n_train = int(N * split)
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]

def svd_basis_from_weights(W: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Return an orthonormal basis U in R^{C x r} for the row-space of W (W in R^{K x C})."""
    WT = W.T  # [C, K]
    if WT.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    U, S, _ = np.linalg.svd(WT, full_matrices=False)
    r = int((S > tol).sum()) if S.size else 0
    return U[:, :r] if r > 0 else U[:, :0]

def union_basis(Uc: np.ndarray, Us: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if Uc.size == 0 and Us.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    M = Uc if Us.size == 0 else (Us if Uc.size == 0 else np.concatenate([Uc, Us], axis=1))
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    r = int((S > tol).sum()) if S.size else 0
    return U[:, :r] if r > 0 else U[:, :0]

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total, correct, total_loss = 0, 0, 0.0
    ce = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = ce(logits, yb)
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return acc, avg_loss

def train_linear_probe(
    X_train: np.ndarray, y_train_idx: np.ndarray,
    X_test: np.ndarray, y_test_idx: np.ndarray,
    out_dim: int,
    bias: bool,
    centering: bool,
    *,
    device: torch.device,
    lr: float = 1e-2,
    batch_size: int = 2048,
    epochs: int = 20,
    init_with_projector: np.ndarray | None = None,  # P in R^{C x C}; init W := W @ P
    project_with: np.ndarray | None = None,         # P in R^{C x C}; features X := X @ P
) -> Dict[str, Any]:
    """Train a single-layer linear classifier with SGD (no momentum)."""

    # Prepare tensors (no shuffling)
    if project_with is not None:
        P = project_with.astype(np.float32)  # [C, C]
        X_train_t = torch.tensor(X_train @ P, dtype=torch.float32)
        X_test_t  = torch.tensor(X_test  @ P, dtype=torch.float32) # Just noting here that test is also projected
    else:
        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        X_test_t  = torch.tensor(X_test, dtype=torch.float32)
    in_dim = X_train.shape[1]  # stays C

    if centering: # centering the entire training set 
        mean_train = X_train_t.mean(dim=0, keepdim=True)  # [1, C]
        X_train_t -= mean_train
        X_test_t  -= mean_train  # center test with train mean

    y_train_t = torch.tensor(y_train_idx, dtype=torch.long)
    y_test_t  = torch.tensor(y_test_idx, dtype=torch.long)

    train_ds = TensorDataset(X_train_t, y_train_t)
    test_ds  = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    # Model
    model = nn.Linear(in_dim, out_dim, bias=bias).to(device) # Note the bias here

    # Init with projector if requested (only affects weights; bias zeros)
    if init_with_projector is not None: 
        P = torch.tensor(init_with_projector, dtype=torch.float32, device=device)  # [C, C]
        with torch.no_grad():
            Wrand = torch.randn(out_dim, in_dim, device=device) * 0.02
            W0 = Wrand @ P  # rows lie in span(U)
            model.weight.copy_(W0)
            model.bias.zero_() if model.bias is not None else None
    else:
        nn.init.zeros_(model.bias) if model.bias is not None else None
        nn.init.kaiming_uniform_(model.weight, a=np.sqrt(5))

    # Optim & loss
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()

    # Training loop (epoch-level tqdm with stats in the bar)
    train_log = []
    epoch_bar = tqdm(range(1, epochs + 1), desc='Epochs', leave=True)
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        total, correct = 0, 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = ce(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running_loss += loss.item() * yb.size(0) # since loss defaults to mean over batch
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        train_acc = correct / max(total, 1)
        train_loss = running_loss / max(total, 1)
        test_acc, test_loss = evaluate(model, test_loader, device)
        epoch_bar.set_postfix({
            'train_acc': f"{train_acc:.4f}",
            'test_acc': f"{test_acc:.4f}",
            'loss': f"{train_loss:.4f}",
        })

        train_log.append({
            'epoch': epoch,
            'train_acc': float(train_acc),
            'test_acc': float(test_acc),
            'loss': float(train_loss),
            'test_loss': float(test_loss),
        })

    # Extract final weights
    W = model.weight.detach().cpu().numpy()
    b = model.bias.detach().cpu().numpy() if model.bias is not None else None

    return {
        'W': W, 'b': b, 'train_log': train_log,
    } if model.bias is not None else {'W': W, 'train_log': train_log}

# --------------------------- Main per-layer ---------------------------

def process_layer(layer_path: Path, out_layer_dir: Path, args) -> Dict[str, Any]:
    out_layer_dir.mkdir(parents=True, exist_ok=False)

    data = np.load(layer_path)
    X = data['X']                 # [N, C]
    y_color_oh = data['y_color']  # [N, 5]
    y_shape_oh = data['y_shape']  # [N, 5]
    y_pair_oh  = data['y_pair']   # [N, 10]

    y_color = to_indices_from_onehot(y_color_oh) # this is a bit redundant but ok
    y_shape = to_indices_from_onehot(y_shape_oh)
    y_pair  = to_indices_from_onehot(y_pair_oh)

    # Split (no shuffling)
    Xtr, Xte, yc_tr, yc_te = split_train_test_no_shuffle(X, y_color, args.train_split)
    _,  _, ys_tr, ys_te = split_train_test_no_shuffle(X, y_shape, args.train_split)
    _,  _, yp_tr, yp_te = split_train_test_no_shuffle(X, y_pair,  args.train_split)

    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))

    # 1) Color probe
    color_res = train_linear_probe(
        Xtr, yc_tr, Xte, yc_te,
        out_dim=5,
        device=device,
        lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, bias=args.bias, centering=args.centering
    )
    np.savez(out_layer_dir / 'color_probe.npz', W=color_res['W'], b=color_res['b']) if args.bias else np.savez(out_layer_dir / 'color_probe.npz', W=color_res['W'])

    # 2) Shape probe
    shape_res = train_linear_probe(
        Xtr, ys_tr, Xte, ys_te,
        out_dim=5,
        device=device,
        lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, bias=args.bias, centering=args.centering
    )
    np.savez(out_layer_dir / 'shape_probe.npz', W=shape_res['W'], b=shape_res['b']) if args.bias else np.savez(out_layer_dir / 'shape_probe.npz', W=shape_res['W'])

    # Build subspaces and projector P = U U^T
    Uc = svd_basis_from_weights(color_res['W'])  # [C, r_c]
    Us = svd_basis_from_weights(shape_res['W'])  # [C, r_s]
    Uu = union_basis(Uc, Us)                     # [C, r_u]
    P_u = Uu @ Uu.T                              # [C, C] (orthogonal projector)
    np.save(out_layer_dir / 'color_basis_U.npy', Uc)
    np.save(out_layer_dir / 'shape_basis_U.npy', Us)
    np.save(out_layer_dir / 'union_basis_U.npy', Uu)
    np.save(out_layer_dir / 'union_projector.npy', P_u)

    # 3) Pair probe: init weights entirely within union subspace (projector)
    pair3_res = train_linear_probe(
        Xtr, yp_tr, Xte, yp_te,
        out_dim=10,
        device=device,
        lr=args.lr, batch_size=args.batch_size, epochs=args.epochs,
        init_with_projector=P_u, 
        bias=args.bias, centering=args.centering
    )
    np.savez(out_layer_dir / 'pair_probe3_union_init.npz', W=pair3_res['W'], b=pair3_res['b']) if args.bias else np.savez(out_layer_dir / 'pair_probe3_union_init.npz', W=pair3_res['W'])

    # 4) Pair probe: project features with projector, then train
    pair4_res = train_linear_probe(
        Xtr, yp_tr, Xte, yp_te,
        out_dim=10,
        device=device,
        lr=args.lr, batch_size=args.batch_size, epochs=args.epochs,
        project_with=P_u,
        init_with_projector=P_u,
        bias=args.bias, centering=args.centering
    )
    np.savez(out_layer_dir / 'pair_probe4_proj_features.npz', W=pair4_res['W'], b=pair4_res['b']) if args.bias else np.savez(out_layer_dir / 'pair_probe4_proj_features.npz', W=pair4_res['W'])

    # Logs / metrics
    layer_log = {
        'color': color_res['train_log'],
        'shape': shape_res['train_log'],
        'pair3_union_init': pair3_res['train_log'],
        'pair4_proj_features': pair4_res['train_log'],
    }
    with open(out_layer_dir / 'train_log.json', 'w') as f:
        json.dump(layer_log, f, indent=2)

    return layer_log

# --------------------------- Entry point ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acts_dir', type=str, default="activations",
                   help='Directory containing layer_XX.npz files')
    ap.add_argument('--out_dir', type=str, default="probes",
                   help='Output directory for probes per layer')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--train_split', type=float, default=0.8,
                   help='Fraction for training split (no shuffling)')
    ap.add_argument("--bias", type=bool, default=False)
    ap.add_argument('--centering', type=bool, default=True)
    ap.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    ap.add_argument('--seed', type=int, default=2342)
    args = ap.parse_args()

    set_seed(args.seed)

    acts_dir = Path(args.acts_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    layer_files = sorted(acts_dir.glob('layer_*.npz'))
    if not layer_files:
        raise FileNotFoundError(f"No layer_*.npz files found in {acts_dir}")

    summary = {}
    for lf in layer_files:
        layer_name = lf.stem  # e.g., layer_00
        print(f"\n=== Processing {layer_name} ===")
        out_layer_dir = out_dir / layer_name
        res = process_layer(lf, out_layer_dir, args)
        summary[layer_name] = res

    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved probe weights, bases, projector, and logs under: {out_dir}")

if __name__ == '__main__':
    main()
