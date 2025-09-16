"""
Forward-pass a folder of 224x224 images (laid out on a 14x14 patch grid) through
facebook/dino-vitb16 using vit_prisma hooks, collect per-layer patch activations
for each object based on its grid_id (1..196), and save per-layer datasets with
one-hot labels for color, shape, and (color, shape) pair.

Example:
    python generate_activations.py \
        --data_root out \
        --model_name facebook/dino-vitb16 \
        --batch_size 64 \
        --num_workers 4 \
        --normalize imagenet \
        --out_dir activations_dino_b16
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# vit_prisma imports provided by the user
from vit_prisma.models.model_loader import load_hooked_model
from vit_prisma.utils import prisma_utils

# ---------------------------------------------------------------------
# Constants that must match the synthetic-data generator
# ---------------------------------------------------------------------

GRID_SIZE = 14  # 14x14 -> 196 patches
IMG_SIZE = 224

COLORS = ["red", "blue", "green", "yellow", "purple"]
SHAPES = ["circle", "triangle", "square", "star", "pentagon"]

# Pairs mapped to indices 0..9 EXACTLY in this order:
ALLOWED_PAIRS: List[Tuple[str, str]] = [
    ('red',    'circle'),
    ('blue',   'circle'),
    ('green',  'triangle'),
    ('yellow', 'triangle'),
    ('purple', 'square'),
    ('red',    'square'),
    ('blue',   'star'),
    ('green',  'star'),
    ('yellow', 'pentagon'),
    ('purple', 'pentagon'),
]

COLOR2IDX = {c: i for i, c in enumerate(COLORS)}
SHAPE2IDX = {s: i for i, s in enumerate(SHAPES)}
PAIR2IDX  = {pair: i for i, pair in enumerate(ALLOWED_PAIRS)}

# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

class ImageSet(Dataset):
    """
    Returns (image_tensor, filename_str). Object-level labels are looked up
    separately via a dict keyed by filename.
    """
    def __init__(self, img_dir: Path, transform):
        self.img_dir = Path(img_dir)
        self.paths = sorted([p for p in self.img_dir.glob("*.png")])
        if not self.paths:
            raise FileNotFoundError(f"No PNGs found in {self.img_dir}")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        x = self.transform(img)
        return x, p.name  # just the filename; full path reconstructed as needed


def load_object_table(labels_csv: Path) -> Dict[str, List[Dict]]:
    """
    Read object_labels.csv and group rows by filename.

    CSV columns expected: filename, object_index, color, shape, grid_id
    """
    table: Dict[str, List[Dict]] = {}
    with open(labels_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"filename", "object_index", "color", "shape", "grid_id"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"{labels_csv} missing required columns {required}")

        for row in reader:
            fname = row["filename"]
            color = row["color"].strip().lower()
            shape = row["shape"].strip().lower()
            grid_id = int(row["grid_id"])  # 1..196

            if (color, shape) not in PAIR2IDX:
                # Skip any objects outside ALLOWED_PAIRS (shouldn't happen)
                raise ValueError(f"Dataset contains invalid pair: {color}, {shape}")

            rec = {
                "grid_id": grid_id,                    # 1..196 (CLS=0)
                "color_idx": COLOR2IDX[color],         # 0..4
                "shape_idx": SHAPE2IDX[shape],         # 0..4
                "pair_idx":  PAIR2IDX[(color, shape)], # 0..9
                "color": color,
                "shape": shape,
            }
            table.setdefault(fname, []).append(rec)
    return table

# ---------------------------------------------------------------------
# One-hot helpers
# ---------------------------------------------------------------------

def one_hot(indices: np.ndarray, depth: int) -> np.ndarray:
    y = np.zeros((indices.shape[0], depth), dtype=np.float32)
    y[np.arange(indices.shape[0]), indices] = 1.0
    return y

# ---------------------------------------------------------------------
# Main extraction logic
# ---------------------------------------------------------------------

def build_transform(normalize: str):
    """
    Return torchvision transform for 224x224 ViT input.
    normalize: 'none' or 'imagenet'
    """
    t = [transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()]
    if normalize.lower() == "imagenet":
        # DINO models are commonly evaluated with ImageNet normalization
        t.append(transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225]))
    elif normalize.lower() == "none":
        pass
    else:
        raise ValueError("--normalize must be 'none' or 'imagenet'")
    return transforms.Compose(t)


def extract_and_save(
    data_root: Path,
    out_dir: Path,
    model_name: str,
    batch_size: int,
    num_workers: int,
    device_str: str,
    normalize: str,
):
    device = torch.device(device_str if device_str != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    img_dir = data_root / "images"
    labels_csv = data_root / "object_labels.csv"

    obj_table = load_object_table(labels_csv)
    transform = build_transform(normalize)
    ds = ImageSet(img_dir, transform)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load hooked ViT
    model = load_hooked_model(
        model_name,
        center_writing_weights=True,
        fold_ln=True,
        refactor_factored_attn_matrices=True,
        device=device,
    ).to(device)
    model.eval()

    # Number of layers (vit_prisma models expose this on cfg)
    try:
        L = int(model.cfg.n_layers)
    except Exception:
        # Fallback: common for ViT-B/16
        L = 12

    # We will accumulate per-layer features in python lists and concatenate at the end.
    # Each entry corresponds to ONE OBJECT (not one image).
    layer_feats: List[List[np.ndarray]] = [ [] for _ in range(L) ]
    color_idx_all: List[int] = []
    shape_idx_all: List[int] = []
    pair_idx_all:  List[int] = []
    meta_rows: List[Tuple[str, int, str, str]] = []  # (filename, grid_id, color, shape)

    with torch.no_grad():
        for xb, fnames in dl:
            xb = xb.to(device, non_blocking=True)

            # Forward with cache
            _, cache = model.run_with_cache(xb)

            # Collect all per-layer activations for this batch
            # Each entry: t_l has shape [B, 1+P, C] where P=196, C=hidden size
            layer_ts = []
            for l in range(L):
                name = prisma_utils.get_act_name("resid_mid", l, None)
                t = cache[name]  # [B, 1+P, C]
                # Move once to CPU to avoid repeated transfers when indexing
                layer_ts.append(t.detach().cpu())

            B = xb.shape[0]

            # For each image in the batch, extract per-object vectors
            for b in range(B):
                fname = fnames[b]
                objects = obj_table.get(fname, [])
                if not objects:
                    continue  # no objects for this image (unlikely in the generator)

                for obj in objects:
                    grid_id = obj["grid_id"]   # 1..196 (CLS=0)
                    # For robustness, clamp (but this should already be valid)
                    if grid_id < 1 or grid_id > GRID_SIZE * GRID_SIZE:
                        raise ValueError(f"Invalid grid_id {grid_id} for object in {fname}")

                    # For each layer, pull the patch token activation at grid_id
                    for l in range(L):
                        t_l = layer_ts[l]  # [B, 1+P, C] on CPU
                        vec = t_l[b, grid_id, :].numpy().astype(np.float32)  # (C,) KEY STEP!!!
                        layer_feats[l].append(vec)

                    # Labels & meta (only once per object)
                    color_idx_all.append(int(obj["color_idx"]))
                    shape_idx_all.append(int(obj["shape_idx"]))
                    pair_idx_all.append(int(obj["pair_idx"]))
                    meta_rows.append((fname, grid_id, obj["color"], obj["shape"]))

            # Free cache tensors ASAP
            del cache
            del layer_ts

    # Convert label indices to arrays + one-hots
    color_idx_arr = np.asarray(color_idx_all, dtype=np.int64)
    shape_idx_arr = np.asarray(shape_idx_all, dtype=np.int64)
    pair_idx_arr  = np.asarray(pair_idx_all,  dtype=np.int64)

    y_color_oh = one_hot(color_idx_arr, depth=len(COLORS))     # [N, 5] # Are these necessary?
    y_shape_oh = one_hot(shape_idx_arr, depth=len(SHAPES))     # [N, 5]
    y_pair_oh  = one_hot(pair_idx_arr,  depth=len(ALLOWED_PAIRS))  # [N, 10]

    # Save per-layer .npz files
    for l in range(L):
        X = np.vstack(layer_feats[l]).astype(np.float32) if layer_feats[l] else np.zeros((0, 0), dtype=np.float32)
        np.savez_compressed(
            out_dir / f"layer_{l:02d}.npz",
            X=X,                      # [N_objects, C]
            y_color=y_color_oh,       # [N_objects, 5]
            y_shape=y_shape_oh,       # [N_objects, 5]
            y_pair=y_pair_oh,         # [N_objects, 10]
            color_idx=color_idx_arr,  # convenience
            shape_idx=shape_idx_arr,
            pair_idx=pair_idx_arr,
        )

    # Save a small metadata CSV tying rows back to images/patches
    meta_csv = out_dir / "objects_meta.csv"
    with open(meta_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "filename", "grid_id", "color", "shape",
                    "color_idx", "shape_idx", "pair_idx"])
        for i, ((fname, gid, color, shape), ci, si, pi) in enumerate(
            zip(meta_rows, color_idx_arr, shape_idx_arr, pair_idx_arr)
        ):
            w.writerow([i, fname, gid, color, shape, int(ci), int(si), int(pi)])

    # Also drop a small mapping JSON for clarity
    with open(out_dir / "label_mappings.json", "w") as f:
        json.dump(
            {
                "colors": {c: COLOR2IDX[c] for c in COLORS},
                "shapes": {s: SHAPE2IDX[s] for s in SHAPES},
                "allowed_pairs": {f"{c}_{s}": PAIR2IDX[(c, s)] for (c, s) in ALLOWED_PAIRS},
                "grid_size": GRID_SIZE,
                "image_size": IMG_SIZE,
                "model_name": model_name,
            },
            f,
            indent=2,
        )

    print(f"Saved per-layer datasets to: {out_dir}")
    print(f" - layer_XX.npz (features + one-hot labels)")
    print(f" - objects_meta.csv")
    print(f" - label_mappings.json")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="dataset",
                   help="Folder containing images/ and object_labels.csv (from the generator)")
    p.add_argument("--out_dir", type=str, default="activations",
                   help="Where to save the per-layer datasets (*.npz) and metadata")
    p.add_argument("--model_name", type=str, default="facebook/dino-vitb16")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto",
                   help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--normalize", type=str, default="imagenet",
                   choices=["none", "imagenet"],
                   help="Input normalization for ViT; 'imagenet' recommended for DINO")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_and_save(
        data_root=Path(args.data_root),
        out_dir=Path(args.out_dir),
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_str=args.device,
        normalize=args.normalize,
    )
