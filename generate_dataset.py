import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

from PIL import Image, ImageDraw

# === Dataset config ===

IMG_SIZE = 224
GRID_SIZE = 14                 # 14 x 14 grid
CELL_SIZE = IMG_SIZE // GRID_SIZE  # 16 pixels
MARGIN_FRAC = 0.15             # margin inside each cell for safe drawing
RANDOM_SEED = 1337             # set None for nondeterministic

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

# Basic RGBs
COLOR2RGB = {
    "red":    (220, 20, 60),
    "blue":   (65, 105, 225),
    "green":  (34, 139, 34),
    "yellow": (255, 215, 0),
    "purple": (138, 43, 226),
}

# === Geometry helpers ===

def cell_bbox(row: int, col: int, margin_frac: float = MARGIN_FRAC) -> Tuple[int, int, int, int]:
    """Return a (left, top, right, bottom) bbox inset within the given grid cell."""
    x0 = col * CELL_SIZE
    y0 = row * CELL_SIZE
    inset = int(round(CELL_SIZE * margin_frac))
    return (x0 + inset, y0 + inset, x0 + CELL_SIZE - inset, y0 + CELL_SIZE - inset)

def polygon_regular(n: int, bbox: Tuple[int, int, int, int], rotation_deg: float = -90) -> List[Tuple[float, float]]:
    """Regular n-gon inside bbox, rotated so one point is up by default."""
    left, top, right, bottom = bbox
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    rx = (right - left) / 2.0
    ry = (bottom - top) / 2.0
    r = min(rx, ry)  # inscribed circle
    pts = []
    rot = math.radians(rotation_deg)
    for i in range(n):
        theta = rot + 2 * math.pi * i / n
        pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    return pts

def polygon_star(bbox: Tuple[int,int,int,int], points: int = 5, inner_ratio: float = 0.5, rotation_deg: float = -90) -> List[Tuple[float,float]]:
    """Star polygon (e.g., 5-point star) inside bbox."""
    left, top, right, bottom = bbox
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    rx = (right - left) / 2.0
    ry = (bottom - top) / 2.0
    r_outer = min(rx, ry)
    r_inner = r_outer * inner_ratio
    pts = []
    rot = math.radians(rotation_deg)
    for i in range(points * 2):
        r = r_outer if i % 2 == 0 else r_inner
        theta = rot + math.pi * i / points
        pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    return pts

def draw_shape(draw: ImageDraw.ImageDraw, shape: str, bbox: Tuple[int,int,int,int], fill_rgb: Tuple[int,int,int]):
    shape = shape.lower()
    if shape == "circle":
        draw.ellipse(bbox, fill=fill_rgb)
    elif shape == "square":
        draw.rectangle(bbox, fill=fill_rgb)
    elif shape == "triangle":
        pts = polygon_regular(3, bbox, rotation_deg=-90)  # point-up
        draw.polygon(pts, fill=fill_rgb)
    elif shape == "pentagon":
        pts = polygon_regular(5, bbox, rotation_deg=-90)
        draw.polygon(pts, fill=fill_rgb)
    elif shape == "star":
        pts = polygon_star(bbox, points=5, inner_ratio=0.45, rotation_deg=-90)
        draw.polygon(pts, fill=fill_rgb)
    else:
        raise ValueError(f"Unknown shape: {shape}")

# === Placement helpers ===

def place_objects_on_grid(num_objects: int, rng: random.Random) -> List[Tuple[int,int]]:
    """Sample distinct (row, col) cells for num_objects."""
    max_cells = GRID_SIZE * GRID_SIZE
    if num_objects > max_cells:
        raise ValueError(f"Requested {num_objects} objects but only {max_cells} grid cells available.")
    all_cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    rng.shuffle(all_cells)
    return all_cells[:num_objects]

def cell_to_grid_id(row: int, col: int) -> int:
    """Row-major 1..(GRID_SIZE*GRID_SIZE) grid id."""
    return row * GRID_SIZE + col + 1

# === Rendering ===

def render_image(
    placements: List[Tuple[int,int,str,str]],
    background: Tuple[int,int,int] = (255,255,255),
) -> Image.Image:
    """
    Render a 224x224 image given placements = list of (row, col, color, shape),
    each object fully inside its grid cell.
    """
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), background)
    draw = ImageDraw.Draw(img)

    for (row, col, color, shape) in placements:
        if (color, shape) not in ALLOWED_PAIRS:
            raise ValueError(f"Forbidden pair: {(color, shape)}")
        if color not in COLOR2RGB:
            raise ValueError(f"Unknown color: {color}")
        bbox = cell_bbox(row, col)
        draw_shape(draw, shape, bbox, COLOR2RGB[color])

    return img

# === Dataset builders ===

def build_random_image_spec(
    rng: random.Random,
    min_objects: int,
    max_objects: int,
    allowed_pairs: Sequence[Tuple[str,str]] = ALLOWED_PAIRS,
) -> Dict[Tuple[str,str], int]:
    """Randomly choose object count and distribute across allowed pairs."""
    if min_objects < 0 or max_objects < min_objects:
        raise ValueError("Invalid min/max objects.")
    total = rng.randint(min_objects, max_objects)
    if total == 0:
        return {}
    counts: Dict[Tuple[str,str], int] = {}
    for _ in range(total):
        pair = rng.choice(allowed_pairs)
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def build_placements_from_counts(
    counts: Dict[Tuple[str,str], int],
    rng: random.Random
) -> List[Tuple[int,int,str,str]]:
    """Turn per-(color,shape) counts into unique grid placements."""
    total = sum(counts.values())
    cells = place_objects_on_grid(total, rng)
    placements: List[Tuple[int,int,str,str]] = []
    i = 0
    for (color, shape), n in counts.items():
        for _ in range(n):
            row, col = cells[i]
            placements.append((row, col, color, shape))
            i += 1
    rng.shuffle(placements)
    return placements

def save_dataset(
    out_dir: str,
    num_images: int,
    seed: Optional[int] = RANDOM_SEED,
    random_mode: bool = True,
    min_objects: int = 1,
    max_objects: int = 6,
    explicit_specs: Optional[List[Dict[Tuple[str,str], int]]] = None,
    background: Tuple[int,int,int] = (255,255,255),
) -> None:
    """
    Create a dataset.

    Outputs:
      - out_dir/images/*.png
      - out_dir/annotations.csv          (per-image summary)
      - out_dir/object_labels.csv        (one row per object with color, shape, grid_id)

    Args:
        out_dir: output directory
        num_images: number of images to generate
        seed: RNG seed (None for nondeterministic)
        random_mode: if True, use random specs; else use explicit_specs
        min_objects, max_objects: only used in random_mode
        explicit_specs: list of dicts mapping (color, shape) -> count for each image
        background: background color
    """
    rng = random.Random(seed)
    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Prepare CSVs
    pair_cols = [f"{c}_{s}" for (c, s) in ALLOWED_PAIRS]
    csv_summary_path = out / "annotations.csv"
    csv_labels_path = out / "object_labels.csv"

    with open(csv_summary_path, "w", newline="") as f_sum, open(csv_labels_path, "w", newline="") as f_lbl:
        summary_writer = csv.writer(f_sum)
        labels_writer = csv.writer(f_lbl)

        # headers
        summary_writer.writerow(["filename", "total_objects"] + pair_cols + ["placements_json"])
        labels_writer.writerow(["filename", "object_index", "color", "shape", "grid_id"])

        for idx in range(num_images):
            if random_mode:
                counts = build_random_image_spec(rng, min_objects, max_objects)
            else:
                if explicit_specs is None:
                    raise ValueError("explicit_specs must be provided when random_mode=False.")
                if idx >= len(explicit_specs):
                    raise ValueError(f"Not enough explicit specs provided for image {idx}.")
                counts = explicit_specs[idx]

            # Validate counts only use allowed pairs
            for pair in counts:
                if pair not in ALLOWED_PAIRS:
                    raise ValueError(f"Forbidden pair in explicit spec: {pair}")

            placements = build_placements_from_counts(counts, rng)
            img = render_image(placements, background=background)
            filename = f"img_{idx:06d}.png"
            img.save(img_dir / filename)

            # Per-image summary row (kept for convenience/debug)
            total_objects = len(placements)
            row_counts = [counts.get((c, s), 0) for (c, s) in ALLOWED_PAIRS]
            placements_json = json.dumps(
                [
                    {
                        "row": r,
                        "col": c,
                        "grid_id": cell_to_grid_id(r, c),
                        "color": color,
                        "shape": shape,
                    }
                    for (r, c, color, shape) in placements
                ]
            )
            summary_writer.writerow([filename, total_objects] + row_counts + [placements_json])

            # Per-object labels (what you asked for)
            for j, (r, c, color, shape) in enumerate(placements):
                grid_id = cell_to_grid_id(r, c)  # 1..196
                labels_writer.writerow([filename, j, color, shape, grid_id])

    print(f"Saved {num_images} images to {img_dir}")
    print(f"Per-image summary: {csv_summary_path}")
    print(f"Per-object labels: {csv_labels_path}")

# === Example usage ===
if __name__ == "__main__":
    # RANDOM MODE EXAMPLE
    save_dataset(
        out_dir="dataset",
        num_images=1000,
        seed=1337,
        random_mode=True,
        min_objects=5,
        max_objects=5,
    )
